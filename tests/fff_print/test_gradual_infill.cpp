#include <catch2/catch_all.hpp>
#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <initializer_list>
#include <memory>
#include <vector>

#include "libslic3r/libslic3r.h"
#include "libslic3r/Config.hpp"
#include "libslic3r/Model.hpp"
#include "libslic3r/Print.hpp"
#include "libslic3r/PrintConfig.hpp"
#include "libslic3r/Layer.hpp"
#include "libslic3r/Surface.hpp"
#include "libslic3r/ExtrusionEntity.hpp"
#include "libslic3r/ExtrusionEntityCollection.hpp"
#include "libslic3r/ExPolygon.hpp"
#include "libslic3r/Fill/FillBase.hpp"
#include "libslic3r/Fill/FillGyroid.hpp"
#include "libslic3r/Flow.hpp"
#include "libslic3r/Line.hpp"
#include "libslic3r/Point.hpp"
#include "libslic3r/Polyline.hpp"

#include "test_helpers.hpp"

using namespace Slic3r;
using namespace Slic3r::Test;

namespace {

// Set up a single centred cube without going through Test::init_print(), whose arrange step
// throws "Objects could not fit on the bed" in this checkout for every [PrintObject] test.
static void process_cube(Slic3r::Print &print, Slic3r::Model &model,
                         std::initializer_list<Slic3r::ConfigBase::SetDeserializeItem> config_items)
{
    DynamicPrintConfig config = DynamicPrintConfig::full_print_config();
    config.set_deserialize_strict(config_items);

    ModelObject *object = model.add_object();
    object->name = "cube.stl";
    object->add_volume(Slic3r::Test::cube(20));
    object->add_instance();
    object->instances.front()->set_offset(Vec3d(100., 100., 0.));
    object->ensure_on_bed();
    print.auto_assign_extruders(object);

    print.apply(model, config);
    print.validate();
    print.set_status_silent();
    print.process();
}

// Extruded length of sparse infill per layer index. This is what actually reaches the
// G-code, so it proves the density override is honoured by Fill.cpp and not merely recorded.
static std::vector<double> sparse_infill_length(const Print &print)
{
    const PrintObject *object = print.objects().front();
    std::vector<double> per_layer(object->layers().size(), 0.);
    for (size_t i = 0; i < object->layers().size(); ++ i)
        for (const LayerRegion *layerm : object->layers()[i]->regions())
            for (const ExtrusionEntity *entity : layerm->fills.flatten().entities)
                if (entity->role() == erInternalInfill)
                    per_layer[i] += unscale<double>(entity->length());
    return per_layer;
}

// Density overrides assigned by PrintObject::gradual_infill(), per layer index.
static std::vector<std::vector<float>> collect_overrides(const Print &print)
{
    const PrintObject *object = print.objects().front();
    std::vector<std::vector<float>> per_layer(object->layers().size());
    for (size_t i = 0; i < object->layers().size(); ++ i)
        for (const LayerRegion *layerm : object->layers()[i]->regions())
            for (const Surface &surface : layerm->fill_surfaces.surfaces)
                if (surface.density_override >= 0.f)
                    per_layer[i].emplace_back(surface.density_override);
    return per_layer;
}

// The mean distance between neighbouring gyroid waves, measured on the pattern itself. The infill
// angle cancels the gyroid's correction angle, so at z 0 the waves run along Y and a line along X
// crosses each of them once. The line sits a little off the middle so that it does not hit a wave
// vertex exactly (a vertex on the line would count twice).
static double measured_gyroid_wave_spacing(double spacing, double density)
{
    const double    size = 60.;
    const ExPolygon square{ Points{ Point::new_scale(0., 0.), Point::new_scale(size, 0.), Point::new_scale(size, size),
                                    Point::new_scale(0., size) } };
    std::unique_ptr<Fill> filler(Fill::new_from_type(ipGyroid));
    filler->spacing = float(spacing);
    filler->angle   = float(-FillGyroid::CorrectionAngle * M_PI / 180.);
    filler->z       = 0.;
    FillParams params;
    params.density           = float(density);
    params.dont_adjust       = true;
    params.anchor_length_max = 0.f; // The bare waves, without connections along the boundary.
    Surface surface(stInternal, square);
    const Polylines waves = filler->fill_surface(&surface, params);

    const Line          probe(Point::new_scale(0., 0.5 * size + 0.0137), Point::new_scale(size, 0.5 * size + 0.0137));
    std::vector<double> crossings;
    for (const Polyline &wave : waves)
        for (const Line &segment : wave.lines()) {
            Point ip;
            if (segment.intersection(probe, &ip))
                crossings.push_back(unscale<double>(ip.x()));
        }
    std::sort(crossings.begin(), crossings.end());
    REQUIRE(crossings.size() > 5);
    return (crossings.back() - crossings.front()) / double(crossings.size() - 1);
}

} // namespace

SCENARIO("Gradual infill below top shells", "[GradualInfill]") {
    const double base = 0.10;

    GIVEN("A 20mm cube at 10% rectilinear infill") {
        WHEN("max_infill_bridge_length is 0 (feature off)") {
            Slic3r::Print print; Slic3r::Model model;
            process_cube(print, model, {
                { "sparse_infill_density",     10 },
                { "sparse_infill_pattern",     "rectilinear" },
                { "top_shell_layers",          3 },
                { "max_infill_bridge_length",  0 },
            });
            const auto overrides = collect_overrides(print);
            THEN("no fill surface carries a density override") {
                for (const auto &layer : overrides)
                    REQUIRE(layer.empty());
            }
        }

        WHEN("max_infill_bridge_length is 2mm") {
            Slic3r::Print print; Slic3r::Model model;
            process_cube(print, model, {
                { "sparse_infill_density",     10 },
                { "sparse_infill_pattern",     "rectilinear" },
                { "top_shell_layers",          3 },
                { "max_infill_bridge_length",  2 },
                { "sparse_infill_top_offset",  2 },
            });
            const auto overrides = collect_overrides(print);

            size_t densified_layers = 0, topmost = 0, bottommost = overrides.size();
            for (size_t i = 0; i < overrides.size(); ++ i)
                if (! overrides[i].empty()) {
                    ++ densified_layers;
                    topmost = std::max(topmost, i);
                    bottommost = std::min(bottommost, i);
                }

            THEN("some sparse infill is densified") {
                REQUIRE(densified_layers > 0);
            }
            AND_THEN("every density is a doubling of the configured one, so each added line "
                     "sits on the pattern the layer below already prints") {
                for (const auto &layer : overrides)
                    for (float density : layer) {
                        const double doublings = std::log2(double(density) / base);
                        REQUIRE(doublings >= 1.0 - EPSILON);
                        REQUIRE(std::abs(doublings - std::round(doublings)) < 1e-4);
                    }
            }
            AND_THEN("the densified layers sit under the top shell, not throughout the object") {
                REQUIRE(bottommost > overrides.size() / 2);
                REQUIRE(densified_layers < overrides.size() / 2);
            }
            AND_THEN("nothing is densified inside the top solid shell itself") {
                REQUIRE(topmost + 1 < overrides.size());
            }
            AND_THEN("the extra density reaches the G-code: the densified layers really do "
                     "extrude more sparse infill, and no other layer is touched") {
                Slic3r::Print baseline_print; Slic3r::Model baseline_model;
                process_cube(baseline_print, baseline_model, {
                    { "sparse_infill_density",     10 },
                    { "sparse_infill_pattern",     "rectilinear" },
                    { "top_shell_layers",          3 },
                    { "max_infill_bridge_length",  0 },
                });
                const std::vector<double> baseline = sparse_infill_length(baseline_print);
                const std::vector<double> densified = sparse_infill_length(print);
                REQUIRE(baseline.size() == densified.size());
                for (size_t i = 0; i < baseline.size(); ++ i) {
                    if (overrides[i].empty())
                        REQUIRE_THAT(densified[i], Catch::Matchers::WithinRel(baseline[i], 1e-9));
                    else
                        REQUIRE(densified[i] > baseline[i] * 1.5);
                }
            }
        }

        WHEN("the pattern is one whose lines do not nest when the density doubles") {
            Slic3r::Print print; Slic3r::Model model;
            process_cube(print, model, {
                { "sparse_infill_density",     10 },
                { "sparse_infill_pattern",     "concentric" },
                { "top_shell_layers",          3 },
                { "max_infill_bridge_length",  2 },
            });
            const auto overrides = collect_overrides(print);
            THEN("the feature leaves it alone") {
                for (const auto &layer : overrides)
                    REQUIRE(layer.empty());
            }
        }
    }
}

TEST_CASE("Gradual infill takes the gyroid line gap from the real wave spacing", "[GradualInfill]")
{
    // 12 % gyroid in a 20 mm cube with 3 top shells. The feature must compare the max bridge length
    // with the gap the gyroid really leaves between its waves, not with a gap about 3 times smaller.
    const double density = 0.12;
    struct Result { double spacing; std::vector<std::vector<float>> overrides; std::vector<double> sparse; };
    const auto   slice = [](double max_length) {
        Slic3r::Print print; Slic3r::Model model;
        process_cube(print, model, {
            { "sparse_infill_density",     12 },
            { "sparse_infill_pattern",     "gyroid" },
            { "top_shell_layers",          3 },
            { "max_infill_bridge_length",  max_length },
            { "sparse_infill_top_offset",  2 },
        });
        // The line spacing of the sparse infill, as gradual_infill() computes it.
        const PrintObject *object  = print.objects().front();
        const double       spacing = object->layers()[object->layers().size() / 2]->regions().front()->flow(frInfill).spacing();
        return Result{ spacing, collect_overrides(print), sparse_infill_length(print) };
    };
    const auto all_densities = [](const Result &result) {
        std::vector<float> out;
        for (const auto &layer : result.overrides)
            out.insert(out.end(), layer.begin(), layer.end());
        return out;
    };

    // The real gap: measured on the waves the gyroid filler lays down at this spacing and density.
    const Result baseline     = slice(0.);
    const double spacing      = baseline.spacing;
    const double wave_spacing = measured_gyroid_wave_spacing(spacing, density);
    const double gap          = wave_spacing - spacing;
    CAPTURE(spacing, wave_spacing, gap);
    // The waves sit M_PI pattern units apart, one pattern unit being spacing / (density * DensityAdjust).
    CHECK_THAT(wave_spacing, Catch::Matchers::WithinRel(M_PI * spacing / (density * FillGyroid::DensityAdjust), 0.03));

    // A max length a quarter below the real gap needs one doubling: 24 % halves the wave spacing.
    const Result             one_step  = slice(0.75 * gap);
    const std::vector<float> densified = all_densities(one_step);
    REQUIRE(! densified.empty());
    for (float d : densified)
        CHECK_THAT(double(d), Catch::Matchers::WithinRel(2. * density, 1e-4));
    // The density reaches the G-code: the densified layers extrude clearly more sparse infill, every other layer the
    // same as without the feature.
    REQUIRE(one_step.sparse.size() == baseline.sparse.size());
    for (size_t i = 0; i < baseline.sparse.size(); ++ i) {
        CAPTURE(i);
        if (one_step.overrides[i].empty())
            CHECK_THAT(one_step.sparse[i], Catch::Matchers::WithinRel(baseline.sparse[i], 1e-9));
        else
            CHECK(one_step.sparse[i] > 1.5 * baseline.sparse[i]);
    }

    // A max length a tenth above the real gap needs none.
    CHECK(all_densities(slice(1.1 * gap)).empty());
}
