#include <catch2/catch_all.hpp>
#include <catch2/catch_message.hpp>
#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>
#include <catch2/matchers/catch_matchers.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>

#include "libslic3r/BoundingBox.hpp"
#include "libslic3r/ClipperUtils.hpp"
#include "libslic3r/ExPolygon.hpp"
#include "libslic3r/ExtrusionEntity.hpp"
#include "libslic3r/ExtrusionEntityCollection.hpp"
#include "libslic3r/Flow.hpp"
#include "libslic3r/Geometry.hpp"
#include "libslic3r/Layer.hpp"
#include "libslic3r/Line.hpp"
#include "libslic3r/Model.hpp"
#include "libslic3r/Point.hpp"
#include "libslic3r/Polygon.hpp"
#include "libslic3r/Print.hpp"
#include "libslic3r/PrintConfig.hpp"
#include "libslic3r/Surface.hpp"
#include "libslic3r/TriangleMesh.hpp"
#include "libslic3r/libslic3r.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <limits>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include "test_helpers.hpp"

using namespace Slic3r;
using namespace Slic3r::Test;

// zs/tier1: only the "Bridge anchor walls" tests of PR #17881. The upstream file also holds the tests of
// PR #17382 (bridges in another filament), which zs/tier1 does not have, so they are left out.

TEST_CASE("Bridge anchor walls extend a bridge over that many walls of the layer below", "[Bridge]")
{
    const char *wall_generator = GENERATE("classic", "arachne");
    CAPTURE(wall_generator);

    // Two 10x20x6mm pillars 10mm apart, bridged at z=[5,9] by a 30x20mm deck over both of them, all in one object. The
    // deck is bridged across the gap on its first layer (print_z 5.2), with the pillars around it filled sparsely beyond
    // their vertical shells: the deck is thick enough for its top shells not to reach down to it.
    DynamicPrintConfig config = multifilament_config(1, {
        { "wall_generator",             wall_generator },
        { "layer_height",               0.2 },
        { "initial_layer_print_height", 0.2 },
        { "wall_loops",                 3 },
        { "sparse_infill_density",      "15%" },
        { "bottom_shell_layers",        3 },
        { "top_shell_layers",           3 },
        { "top_shell_thickness",        0 },
        { "outer_wall_line_width",      0.42 },
        { "inner_wall_line_width",      0.45 },
        { "enable_support",             false },
    });

    // The shortest reach of the bridge lines past the gap, on either side, measured to the edge of the extrusion.
    const auto shortest_anchor = [&config](int anchor_walls, double &perimeter_spacing, double &anchor_expected) {
        config.set_deserialize_strict("bridge_anchor_walls", std::to_string(anchor_walls));
        TriangleMesh mesh = make_cube(10., 20., 6.);
        TriangleMesh far_pillar = make_cube(10., 20., 6.);
        far_pillar.translate(20.f, 0.f, 0.f);
        mesh.merge(far_pillar);
        TriangleMesh deck = make_cube(30., 20., 4.);
        deck.translate(0.f, 0.f, 5.f);
        mesh.merge(deck);
        Print print;
        Model model;
        init_print({ mesh }, print, model, config);
        print.process();
        const Layer *layer = nullptr;
        for (const Layer *l : print.objects().front()->layers())
            if (std::abs(l->print_z - 5.2) < EPSILON)
                layer = l;
        REQUIRE(layer != nullptr);
        REQUIRE(! layer->regions().empty());
        const LayerRegion *layerm = layer->regions().front();
        perimeter_spacing = layerm->flow(frPerimeter).spacing();
        anchor_expected   = layerm->flow(frExternalPerimeter).spacing() + perimeter_spacing * (anchor_walls - 1);
        const BoundingBox gap = get_extents(diff_ex(layer->lslices, layer->lower_layer->lslices));
        double shortest = std::numeric_limits<double>::max();
        size_t anchored = 0;
        for (const LayerRegion *region : layer->regions())
            for_each_extrusion_path(region->fills, [&](const ExtrusionPath &path) {
                if (path.role() != erBridgeInfill)
                    return;
                for (const Line &line : path.polyline.to_polyline().lines()) {
                    // Only the lines across the gap, away from the walls along the outline.
                    if (std::abs(line.b.x() - line.a.x()) < gap.size().x() ||
                        std::abs(line.a.y() - gap.center().y()) > gap.size().y() / 2 - scaled(3.))
                        continue;
                    shortest = std::min(shortest, unscale<double>(gap.min.x() - std::min(line.a.x(), line.b.x())) + path.width / 2.);
                    shortest = std::min(shortest, unscale<double>(std::max(line.a.x(), line.b.x()) - gap.max.x()) + path.width / 2.);
                    ++ anchored;
                }
            });
        REQUIRE(anchored > 10);
        return shortest;
    };

    double perimeter_spacing = 0.;
    double anchor_expected   = 0.;
    const double default_anchor = shortest_anchor(0, perimeter_spacing, anchor_expected);
    const double long_anchor    = shortest_anchor(6, perimeter_spacing, anchor_expected);
    CAPTURE(default_anchor, long_anchor, anchor_expected);
    // By default the bridge reaches over the vertical shell of the pillars next to the gap and about one wall into the
    // sparse infill beyond it.
    CHECK(default_anchor < 0.75 * anchor_expected);
    // With 6 anchor walls it reaches farther, over 6 walls of the pillars.
    CHECK(long_anchor > 0.75 * anchor_expected);
    CHECK(long_anchor > default_anchor + perimeter_spacing);
}

TEST_CASE("Bridge anchor walls extend the sacrificial bridge of a counterbore hole", "[Bridge]")
{
    const char *wall_generator = GENERATE("classic", "arachne");
    CAPTURE(wall_generator);

    DynamicPrintConfig config = multifilament_config(1, {
        { "wall_generator",             wall_generator },
        { "layer_height",               0.2 },
        { "initial_layer_print_height", 0.2 },
        { "wall_loops",                 4 },
        { "sparse_infill_density",      "15%" },
        { "outer_wall_line_width",      0.42 },
        { "inner_wall_line_width",      0.45 },
        { "counterbore_hole_bridging",  "sacrificiallayer" },
        { "enable_support",             false },
    });

    // A 30x30x6mm block with a square counterbore: a 12x12mm pocket at z=[0,3], continued by a 5x5mm hole at z=[3,6].
    // Both are built of four bars around the opening. The first layer of the upper part (print_z 3.2) is the sacrificial
    // bridge over the pocket.
    const auto frame = [](double size, double opening, double z, double height) {
        const double bar = (size - opening) / 2.;
        TriangleMesh mesh = make_cube(size, bar, height);
        TriangleMesh other = make_cube(size, bar, height);
        other.translate(0.f, float(size - bar), 0.f);
        mesh.merge(other);
        other = make_cube(bar, opening, height);
        other.translate(0.f, float(bar), 0.f);
        mesh.merge(other);
        other = make_cube(bar, opening, height);
        other.translate(float(size - bar), float(bar), 0.f);
        mesh.merge(other);
        mesh.translate(0.f, 0.f, float(z));
        return mesh;
    };

    // The width of the bridge lines extruded on the sacrificial layer, along x (between the centers of the end lines).
    const auto bridge_width = [&config, &frame](int anchor_walls, double &anchor_expected) {
        config.set_deserialize_strict("bridge_anchor_walls", std::to_string(anchor_walls));
        TriangleMesh mesh = frame(30., 12., 0., 3.);
        mesh.merge(frame(30., 5., 3., 3.));
        Print print;
        Model model;
        init_print({ mesh }, print, model, config);
        print.process();
        const Layer *layer = nullptr;
        for (const Layer *l : print.objects().front()->layers())
            if (std::abs(l->print_z - 3.2) < EPSILON)
                layer = l;
        REQUIRE(layer != nullptr);
        REQUIRE(! layer->regions().empty());
        const LayerRegion *layerm = layer->regions().front();
        anchor_expected = layerm->flow(frExternalPerimeter).spacing() + layerm->flow(frPerimeter).spacing() * (anchor_walls - 1);
        BoundingBox bbox;
        for (const LayerRegion *region : layer->regions())
            for_each_extrusion_path(region->fills, [&bbox](const ExtrusionPath &path) {
                if (path.role() == erBridgeInfill)
                    bbox.merge(BoundingBox(path.polyline.to_polyline().points));
            });
        REQUIRE(bbox.defined);
        return unscale<double>(bbox.size().x());
    };

    double anchor_expected = 0.;
    const double default_width = bridge_width(0, anchor_expected);
    const double long_width    = bridge_width(4, anchor_expected);
    CAPTURE(default_width, long_width, anchor_expected);
    // The bridge spans the 12mm pocket. With 4 anchor walls it reaches on both sides over the walls of the pocket, which
    // are more than one wall farther than by default.
    CHECK(default_width > 11.);
    CHECK(long_width > 12. + 2. * 0.75 * anchor_expected);
    CHECK(long_width > default_width + 2. * 0.45);

    // However long, the anchor stays inside the 4 walls along the outline of the 30mm block and never replaces them.
    const double longest_width = bridge_width(20, anchor_expected);
    CAPTURE(longest_width);
    CHECK(longest_width > long_width);
    CHECK(longest_width < 30. - 2. * (0.42 + 3 * 0.4) + 2. * 0.45);
}

TEST_CASE("Bridge anchor walls print the anchor of a thick bridge at the layer height", "[Bridge]")
{
    // The pillars and the deck of the test above, bridged with thick bridges. Also turned by 90 degrees: then the gap
    // runs along Y and every second bridge line runs towards -y.
    const bool along_y = GENERATE(false, true);
    CAPTURE(along_y);
    DynamicPrintConfig config = multifilament_config(1, {
        { "layer_height",               0.2 },
        { "initial_layer_print_height", 0.2 },
        { "wall_loops",                 3 },
        { "sparse_infill_density",      "15%" },
        { "top_shell_layers",           3 },
        { "top_shell_thickness",        0 },
        { "thick_bridges",              true },
        { "enable_support",             false },
    });

    // The heights of all the bridge paths, of those over the gap (grown by about a line width) and of those over the
    // pillars (outside of the gap shrunk by about a line width). thick_on_pillars counts the paths at the nozzle
    // height that reach over the pillars anyway.
    size_t     thick_on_pillars = 0;
    const auto bridge_heights = [&config, &thick_on_pillars, along_y](int anchor_walls, std::vector<float> &all, std::vector<float> &over_gap, std::vector<float> &over_pillars) {
        config.set_deserialize_strict("bridge_anchor_walls", std::to_string(anchor_walls));
        TriangleMesh mesh = along_y ? make_cube(20., 10., 6.) : make_cube(10., 20., 6.);
        TriangleMesh far_pillar = along_y ? make_cube(20., 10., 6.) : make_cube(10., 20., 6.);
        far_pillar.translate(along_y ? 0.f : 20.f, along_y ? 20.f : 0.f, 0.f);
        mesh.merge(far_pillar);
        TriangleMesh deck = along_y ? make_cube(20., 30., 4.) : make_cube(30., 20., 4.);
        deck.translate(0.f, 0.f, 5.f);
        mesh.merge(deck);
        Print print;
        Model model;
        init_print({ mesh }, print, model, config);
        print.process();
        const Layer *layer = nullptr;
        for (const Layer *l : print.objects().front()->layers())
            if (std::abs(l->print_z - 5.2) < EPSILON)
                layer = l;
        REQUIRE(layer != nullptr);
        const ExPolygons gap        = diff_ex(layer->lslices, layer->lower_layer->lslices);
        const ExPolygons inner_gap  = offset_ex(gap, -scaled<float>(0.5));
        const ExPolygons outer_gap  = offset_ex(gap, scaled<float>(0.5));
        for (const LayerRegion *region : layer->regions())
            for_each_extrusion_path(region->fills, [&](const ExtrusionPath &path) {
                if (path.role() != erBridgeInfill)
                    return;
                const Polyline polyline = path.polyline.to_polyline();
                all.push_back(path.height);
                if (diff_pl(Polylines{ polyline }, outer_gap).empty())
                    over_gap.push_back(path.height);
                else if (intersection_pl(Polylines{ polyline }, inner_gap).empty())
                    over_pillars.push_back(path.height);
                if (path.height > 0.3f && ! diff_pl(Polylines{ polyline }, outer_gap).empty())
                    ++ thick_on_pillars;
            });
    };

    std::vector<float> all, over_gap, over_pillars;
    // By default the whole thick bridge is as high as the nozzle diameter, its anchor too.
    bridge_heights(0, all, over_gap, over_pillars);
    REQUIRE(! all.empty());
    for (float height : all)
        CHECK(std::abs(height - 0.4f) < 0.001f);

    // With anchor walls, the part over the pillars is printed at the layer height, the part over the gap as before.
    all.clear();
    over_gap.clear();
    over_pillars.clear();
    thick_on_pillars = 0;
    bridge_heights(6, all, over_gap, over_pillars);
    REQUIRE(! over_gap.empty());
    REQUIRE(! over_pillars.empty());
    for (float height : over_gap)
        CHECK(std::abs(height - 0.4f) < 0.001f);
    for (float height : over_pillars)
        CHECK(std::abs(height - 0.2f) < 0.001f);
    // Every line is split at the edges of the pillars, also the lines that run towards -x.
    CHECK(thick_on_pillars == 0);
}

TEST_CASE("Bridge anchor walls keep the void flow of an extra bridge layer", "[Bridge]")
{
    // The pillars and the deck of the tests above, with thick bridges and a second ("extra") bridge layer. The
    // extra layer (print_z 5.4) lies on the first bridge layer, which spans the gap. There only the anchors over
    // the pillars rest on solid material, so only they get the layer height. Over the gap the extra layer keeps
    // the flow it has without anchor walls.
    DynamicPrintConfig config = multifilament_config(1, {
        { "layer_height",               0.2 },
        { "initial_layer_print_height", 0.2 },
        { "wall_loops",                 3 },
        { "sparse_infill_density",      "15%" },
        { "top_shell_layers",           3 },
        { "top_shell_thickness",        0 },
        { "thick_bridges",              true },
        { "enable_extra_bridge_layer",  "apply_to_all" },
        { "enable_support",             false },
    });

    struct Heights { std::vector<float> all, over_gap, over_pillars; size_t thick_on_pillars = 0; };
    const auto bridge_heights = [&config](int anchor_walls, double print_z) {
        config.set_deserialize_strict("bridge_anchor_walls", std::to_string(anchor_walls));
        TriangleMesh mesh = make_cube(10., 20., 6.);
        TriangleMesh far_pillar = make_cube(10., 20., 6.);
        far_pillar.translate(20.f, 0.f, 0.f);
        mesh.merge(far_pillar);
        TriangleMesh deck = make_cube(30., 20., 4.);
        deck.translate(0.f, 0.f, 5.f);
        mesh.merge(deck);
        Print print;
        Model model;
        init_print({ mesh }, print, model, config);
        print.process();
        const Layer *first = nullptr;
        const Layer *layer = nullptr;
        for (const Layer *l : print.objects().front()->layers()) {
            if (std::abs(l->print_z - 5.2) < EPSILON)
                first = l;
            if (std::abs(l->print_z - print_z) < EPSILON)
                layer = l;
        }
        REQUIRE(first != nullptr);
        REQUIRE(layer != nullptr);
        // The gap is the part of the first bridge layer that the pillars do not carry.
        const ExPolygons gap       = diff_ex(first->lslices, first->lower_layer->lslices);
        const ExPolygons inner_gap = offset_ex(gap, -scaled<float>(0.5));
        const ExPolygons outer_gap = offset_ex(gap, scaled<float>(0.5));
        Heights out;
        for (const LayerRegion *region : layer->regions())
            for_each_extrusion_path(region->fills, [&](const ExtrusionPath &path) {
                if (path.role() != erBridgeInfill)
                    return;
                const Polyline polyline = path.polyline.to_polyline();
                out.all.push_back(path.height);
                if (diff_pl(Polylines{ polyline }, outer_gap).empty())
                    out.over_gap.push_back(path.height);
                else if (intersection_pl(Polylines{ polyline }, inner_gap).empty())
                    out.over_pillars.push_back(path.height);
                if (path.height > 0.3f && ! diff_pl(Polylines{ polyline }, outer_gap).empty())
                    ++ out.thick_on_pillars;
            });
        return out;
    };

    // Without anchor walls both bridge layers are thick bridges, the extra layer too (one back-and-forth path).
    const Heights stock = bridge_heights(0, 5.4);
    REQUIRE(! stock.all.empty());
    for (float height : stock.all)
        CHECK(std::abs(height - 0.4f) < 0.001f);

    for (const double print_z : { 5.2, 5.4 }) {
        CAPTURE(print_z);
        const Heights anchored = bridge_heights(6, print_z);
        REQUIRE(! anchored.over_gap.empty());
        REQUIRE(! anchored.over_pillars.empty());
        // Over the gap: the thick flow of the stock bridge layer, on the extra layer as on the first one.
        for (float height : anchored.over_gap)
            CHECK(std::abs(height - 0.4f) < 0.001f);
        // Over the pillars: the layer height.
        for (float height : anchored.over_pillars)
            CHECK(std::abs(height - 0.2f) < 0.001f);
        CHECK(anchored.thick_on_pillars == 0);
    }
}

TEST_CASE("Turning extra bridge layers off leaves no extra bridge layer area behind", "[Bridge]")
{
    // The pillars and the deck of the tests above, sliced with extra bridge layers and then again in the same Print
    // with them off. The second slice must not keep the area of the old extra layer, else the anchor pass would treat a
    // later layer as an extra bridge layer that no longer exists.
    DynamicPrintConfig config = multifilament_config(1, {
        { "layer_height",               0.2 },
        { "initial_layer_print_height", 0.2 },
        { "wall_loops",                 3 },
        { "sparse_infill_density",      "15%" },
        { "top_shell_layers",           3 },
        { "top_shell_thickness",        0 },
        { "thick_bridges",              true },
        { "bridge_anchor_walls",        6 },
        { "enable_extra_bridge_layer",  "apply_to_all" },
        { "enable_support",             false },
    });
    TriangleMesh mesh = make_cube(10., 20., 6.);
    TriangleMesh far_pillar = make_cube(10., 20., 6.);
    far_pillar.translate(20.f, 0.f, 0.f);
    mesh.merge(far_pillar);
    TriangleMesh deck = make_cube(30., 20., 4.);
    deck.translate(0.f, 0.f, 5.f);
    mesh.merge(deck);
    Print print;
    Model model;
    init_print({ mesh }, print, model, config);
    print.process();
    // The extra layer area and the bridge of the extra layer (print_z 5.4), in the print as it stands.
    const auto extra_area = [&print]() {
        size_t polygons = 0;
        for (const Layer *layer : print.objects().front()->layers())
            for (const LayerRegion *region : layer->regions())
                polygons += region->extra_bridge_layer_expolygons.size();
        return polygons;
    };
    const auto bridge_paths_at = [&print](double print_z) {
        size_t paths = 0;
        for (const Layer *layer : print.objects().front()->layers())
            if (std::abs(layer->print_z - print_z) < EPSILON)
                for (const LayerRegion *region : layer->regions())
                    for_each_extrusion_path(region->fills, [&paths](const ExtrusionPath &path) {
                        if (path.role() == erBridgeInfill)
                            ++ paths;
                    });
        return paths;
    };
    REQUIRE(extra_area() > 0);
    REQUIRE(bridge_paths_at(5.4) > 0);

    config.set_deserialize_strict("enable_extra_bridge_layer", "disabled");
    print.apply(model, config);
    print.process();
    CHECK(extra_area() == 0);
    CHECK(bridge_paths_at(5.4) == 0);
    REQUIRE(bridge_paths_at(5.2) > 0);
}
