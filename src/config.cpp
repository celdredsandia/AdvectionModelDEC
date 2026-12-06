#include "advectiondec/config.hpp"

#include <algorithm>
#include <fstream>
#include <set>
#include <sstream>

#include <yaml-cpp/yaml.h>

#include "advectiondec/fields.hpp"
#include "advectiondec/stepper.hpp"

namespace advectiondec {

namespace {

[[noreturn]] void fail(const std::string& where, const std::string& what)
{
    throw ConfigError(where + ": " + what);
}

void check_keys(const YAML::Node& node, const std::string& where, std::initializer_list<const char*> allowed)
{
    if (!node.IsMap()) fail(where, "expected a mapping");
    const std::set<std::string> ok(allowed.begin(), allowed.end());
    for (const auto& kv : node) {
        const auto key = kv.first.as<std::string>();
        if (!ok.count(key)) {
            std::string list;
            for (const auto& k : ok) list += (list.empty() ? "" : ", ") + k;
            fail(where, "unknown key '" + key + "' (allowed: " + list + ")");
        }
    }
}

template <class T>
void read(const YAML::Node& node, const char* key, const std::string& where, T& out)
{
    const auto v = node[key];
    if (!v) return;
    try {
        out = v.as<T>();
    } catch (const YAML::Exception&) {
        fail(where + "." + key, "invalid value");
    }
}

template <class T>
void read_list(const YAML::Node& node, const char* key, const std::string& where, std::vector<T>& out)
{
    const auto v = node[key];
    if (!v) return;
    try {
        if (v.IsSequence()) out = v.as<std::vector<T>>();
        else out = {v.as<T>()};
    } catch (const YAML::Exception&) {
        fail(where + "." + key, "expected a number or a list of numbers");
    }
}

void read_names(const YAML::Node& node, const char* key, const std::string& where, std::vector<std::string>& out)
{
    const auto v = node[key];
    if (!v) return;
    try {
        if (v.IsSequence()) out = v.as<std::vector<std::string>>();
        else out = {v.as<std::string>()};
    } catch (const YAML::Exception&) {
        fail(where + "." + key, "expected a name or a list of names");
    }
}

Params read_params(const YAML::Node& node, const std::string& where)
{
    Params p;
    if (!node) return p;
    if (!node.IsMap()) fail(where, "expected a mapping");
    for (const auto& kv : node) {
        const auto key = kv.first.as<std::string>();
        std::vector<Real> values;
        try {
            if (kv.second.IsSequence()) values = kv.second.as<std::vector<Real>>();
            else values = {kv.second.as<Real>()};
        } catch (const YAML::Exception&) {
            fail(where + "." + key, "expected a number or a list of numbers");
        }
        p[key] = values;
    }
    return p;
}

void one_of(const std::string& value, const std::string& where, std::initializer_list<const char*> allowed)
{
    for (const char* a : allowed)
        if (value == a) return;
    std::string list;
    for (const char* a : allowed) list += (list.empty() ? "" : ", ") + std::string(a);
    fail(where, "'" + value + "' is not one of " + list);
}

void validate(Config& c)
{
    auto& m = c.mesh;
    if (m.dim < 1 || m.dim > 3) fail("mesh.dim", "must be 1, 2 or 3");
    if (static_cast<int>(m.cells.size()) != m.dim) fail("mesh.cells", "needs one entry per axis");
    for (auto n : m.cells)
        if (n < 4) fail("mesh.cells", "needs at least 4 cells per axis");
    if (m.lengths.empty()) m.lengths.assign(m.dim, 1.0);
    if (m.origin.empty()) m.origin.assign(m.dim, 0.0);
    if (static_cast<int>(m.lengths.size()) != m.dim) fail("mesh.lengths", "needs one entry per axis");
    if (static_cast<int>(m.origin.size()) != m.dim) fail("mesh.origin", "needs one entry per axis");
    for (auto L : m.lengths)
        if (!(L > 0)) fail("mesh.lengths", "must be positive");
    if (m.boundary.empty()) m.boundary.assign(m.dim, "periodic");
    if (static_cast<int>(m.boundary.size()) != m.dim) fail("mesh.boundary", "needs one entry per axis");
    for (const auto& b : m.boundary) one_of(b, "mesh.boundary", {"periodic", "open"});
    if (m.mapping.empty())
        m.mapping = m.open() && c.form.orientation == "twisted" ? "twisted_on_primal" : "straight_on_primal";
    one_of(m.mapping, "mesh.mapping", {"straight_on_primal", "twisted_on_primal"});

    if (c.form.degree < 0 || c.form.degree > m.dim) fail("form.degree", "must be between 0 and mesh.dim");
    one_of(c.form.orientation, "form.orientation", {"straight", "twisted"});
    {
        auto& f = c.form;
        one_of(f.bundle, "form.bundle", {"scalar", "trivial", "tangent", "cotangent"});
        one_of(f.fiber_orientation, "form.fiber_orientation", {"straight", "twisted"});
        if (f.fiber_orientation == "twisted" && f.bundle != "cotangent")
            fail("form.fiber_orientation", "only cotangent fibers may be twisted");
        if (f.bundle == "trivial") {
            if (f.rank < 1) fail("form.rank", "a trivial bundle needs a rank of at least 1");
            if (f.rank > 9) fail("form.rank", "must be at most 9");
        } else {
            const int r = f.bundle == "scalar" ? 1 : m.dim;
            if (f.rank != 0 && f.rank != r)
                fail("form.rank", "a " + f.bundle + " bundle has rank " + std::to_string(r));
            f.rank = r;
        }
    }

    one_of(c.velocity.representation, "velocity.representation", {"flux", "vector"});

    one_of(c.discretization.reconstruction, "discretization.reconstruction", {"centered", "upwind", "weno3", "weno5"});
    if (!(c.discretization.weno_epsilon > 0)) fail("discretization.weno_epsilon", "must be positive");
    const int vo = c.discretization.velocity_order;
    if (vo != 2 && vo != 4 && vo != 6) fail("discretization.velocity_order", "must be 2, 4 or 6");
    one_of(c.discretization.lie_form, "discretization.lie_form", {"cartan", "skew"});
    if (c.discretization.lie_form == "skew" && c.discretization.reconstruction != "centered")
        fail("discretization.lie_form", "skew needs discretization.reconstruction: centered");
    {
        const auto& d = c.discretization;
        one_of(d.upwind_switch, "discretization.upwind_switch", {"sign", "tanh", "algebraic"});
        if (d.switch_width < 0) fail("discretization.switch_width", "must not be negative");
        if (d.upwind_switch != "sign" && !(d.switch_width > 0))
            fail("discretization.switch_width", "must be positive for a smooth upwind switch");
        one_of(d.fiber_term, "discretization.fiber_term", {"gradient", "adjoint"});
        if (d.fiber_term == "adjoint") {
            const auto& f = c.form;
            if (f.bundle != "cotangent" || f.degree != m.dim || f.orientation != "twisted" ||
                f.fiber_orientation != "straight")
                fail("discretization.fiber_term", "adjoint needs a covector-valued twisted top-degree form (form.bundle: "
                                                  "cotangent, form.degree: mesh.dim, form.orientation: twisted, straight "
                                                  "fibers)");
            if (c.velocity.representation != "vector")
                fail("discretization.fiber_term", "adjoint needs velocity.representation: vector");
            if (m.open() && m.mapping != "twisted_on_primal")
                fail("discretization.fiber_term", "adjoint on open grids needs the form on the primal complex "
                                                  "(mesh.mapping: twisted_on_primal, the default)");
            if (m.open() && d.velocity_order != 2)
                fail("discretization.fiber_term", "adjoint on open grids needs discretization.velocity_order: 2");
            if (d.lie_form != "cartan") fail("discretization.fiber_term", "adjoint needs discretization.lie_form: cartan");
        }
    }
    const int dord = c.discretization.density_order;
    if (dord != 2 && dord != 4) fail("discretization.density_order", "must be 2 or 4");
    if (c.velocity.density.profile != "none") {
        if (c.velocity.representation != "flux")
            fail("velocity.density", "density weighting needs velocity.representation: flux");
        if (c.discretization.lie_form != "cartan")
            fail("velocity.density", "density weighting needs discretization.lie_form: cartan");
        if (c.velocity.density.profile == "advected") {
            const auto& f = c.form;
            if (f.degree != m.dim || f.orientation != "twisted" || f.bundle != "scalar")
                fail("velocity.density", "advected needs a scalar twisted top-degree form (the density)");
            if (!c.velocity.density.params.empty())
                fail("velocity.density.params", "advected takes no parameters");
            if (m.open() && m.mapping != "twisted_on_primal")
                fail("velocity.density", "advected on open grids needs the density on the primal complex "
                                         "(mesh.mapping: twisted_on_primal, the default)");
        } else {
            (void)make_profile(c.velocity.density.profile, c.velocity.density.params, m.dim, m.lengths, m.origin,
                               "velocity.density");
        }
        if (dord == 4 && m.open() && m.mapping != "twisted_on_primal")
            fail("discretization.density_order", "4 on open grids needs the density on the primal complex "
                                                 "(mesh.mapping: twisted_on_primal, the default)");
    }
    one_of(c.inflow.data, "inflow.data", {"exact", "zero"});
    one_of(c.inflow.skew, "inflow.skew", {"sat", "strong"});

    if (!(c.time.final_time > 0)) fail("time.final_time", "must be positive");
    if (c.time.dt < 0) fail("time.dt", "must not be negative");
    if (c.time.dt == 0 && !(c.time.cfl > 0)) fail("time.cfl", "must be positive when time.dt is not set");
    try {
        (void)make_stepper(c.time.method);
    } catch (const std::invalid_argument& e) {
        fail("time.method", e.what());
    }

    if (c.run.ranks < 1) fail("run.ranks", "must be at least 1");
    for (const auto& [k, v] : c.run.petsc_options)
        if (k.empty() || k.find_first_of(" \t-") == 0 || k.find_first_of(" \t") != std::string::npos)
            fail("run.petsc_options", "invalid option name '" + k + "'");
        else if (v.find_first_of("\"\\\n") != std::string::npos)
            fail("run.petsc_options." + k, "values may not contain quotes, backslashes or newlines");

    if (c.output.diagnostics_every < 1) fail("output.diagnostics_every", "must be at least 1");
    if (c.output.snapshots_every < 0) fail("output.snapshots_every", "must not be negative");

    // Field and profile names and parameters, and the component count.
    const auto X = make_velocity(c.velocity, m.dim, m.lengths, m.origin);
    if (c.discretization.lie_form == "skew" && !(X->steady() && X->divergence_free()))
        fail("discretization.lie_form", "skew needs a steady, divergence-free velocity field");
    if (c.velocity.density.profile == "advected" && !X->flow_known_at_all_times())
        fail("velocity.density", "advected builds the mass flux from the exact solution, which needs a velocity "
                                 "field whose flow map is known at all times (constant, solid_body, vortex)");
    if (m.open()) {
        const bool dual_hosted = (c.form.orientation == "twisted") != (m.mapping == "twisted_on_primal");
        if (c.discretization.lie_form == "skew" && (c.form.degree != 0 || dual_hosted))
            fail("discretization.lie_form", "on open grids skew supports 0-forms hosted on the primal complex only "
                                            "(the default mapping)");
        if (c.inflow.data == "exact" && !X->flow_known_at_all_times())
            fail("inflow.data", "exact needs a velocity field whose flow map is known at all times (constant, "
                                "solid_body, vortex); use zero");
    }
    const bool vectors = c.form.bundle == "tangent" || c.form.bundle == "cotangent";
    if (!m.open() && c.velocity.field == "solid_body" && vectors)
        fail("velocity.field", "solid_body is not periodic, and the jump of its gradient at the box boundary makes "
                               "tangent and cotangent advection unstable; use vortex, or open boundaries");
    if (c.discretization.lie_form == "skew" && c.form.bundle != "scalar" && c.form.bundle != "trivial")
        fail("discretization.lie_form", "skew needs a scalar or trivial bundle");
    auto& ic = c.initial_condition;
    if (!ic.fiber.empty() && static_cast<int>(ic.fiber.size()) != c.form.rank)
        fail("initial_condition.fiber", "needs one entry per fiber component (form.rank = " +
                                            std::to_string(c.form.rank) + ")");
    (void)make_profile(ic.profile, ic.params, m.dim, m.lengths, m.origin);
    (void)make_initial_condition(c.initial_condition, c.form, m.dim, m.lengths, m.origin);
}

std::string list(const std::vector<Real>& v)
{
    std::ostringstream s;
    s.precision(17);
    s << "[";
    for (std::size_t i = 0; i < v.size(); ++i) s << (i ? ", " : "") << v[i];
    s << "]";
    return s.str();
}

} // namespace

bool MeshConfig::open() const
{
    for (const auto& b : boundary)
        if (b == "open") return true;
    return false;
}

Config parse_config(const std::string& yaml)
{
    YAML::Node root;
    try {
        root = YAML::Load(yaml);
    } catch (const YAML::Exception& e) {
        throw ConfigError(std::string("YAML: ") + e.what());
    }
    if (!root || root.IsNull()) throw ConfigError("config is empty");
    check_keys(root, "config",
               {"name", "mesh", "inflow", "form", "velocity", "initial_condition", "discretization", "time", "output",
                "run"});
    Config c;
    read(root, "name", "config", c.name);

    const auto mesh = root["mesh"];
    if (!mesh) fail("config", "missing 'mesh'");
    check_keys(mesh, "mesh", {"dim", "cells", "lengths", "origin", "boundary", "mapping"});
    read(mesh, "dim", "mesh", c.mesh.dim);
    read_list(mesh, "cells", "mesh", c.mesh.cells);
    read_list(mesh, "lengths", "mesh", c.mesh.lengths);
    read_list(mesh, "origin", "mesh", c.mesh.origin);
    read_names(mesh, "boundary", "mesh", c.mesh.boundary);
    read(mesh, "mapping", "mesh", c.mesh.mapping);
    if (mesh["cells"] && mesh["cells"].IsScalar()) c.mesh.cells.assign(c.mesh.dim, c.mesh.cells.at(0));
    if (mesh["boundary"] && mesh["boundary"].IsScalar()) c.mesh.boundary.assign(c.mesh.dim, c.mesh.boundary.at(0));
    if (const auto in = root["inflow"]) {
        check_keys(in, "inflow", {"data", "skew"});
        read(in, "data", "inflow", c.inflow.data);
        read(in, "skew", "inflow", c.inflow.skew);
    }

    if (const auto f = root["form"]) {
        check_keys(f, "form", {"degree", "orientation", "bundle", "rank", "fiber_orientation"});
        read(f, "degree", "form", c.form.degree);
        read(f, "orientation", "form", c.form.orientation);
        read(f, "bundle", "form", c.form.bundle);
        read(f, "rank", "form", c.form.rank);
        read(f, "fiber_orientation", "form", c.form.fiber_orientation);
    }
    if (const auto v = root["velocity"]) {
        check_keys(v, "velocity", {"field", "representation", "params", "density"});
        read(v, "field", "velocity", c.velocity.field);
        read(v, "representation", "velocity", c.velocity.representation);
        c.velocity.params = read_params(v["params"], "velocity.params");
        if (const auto rho = v["density"]) {
            check_keys(rho, "velocity.density", {"profile", "params"});
            read(rho, "profile", "velocity.density", c.velocity.density.profile);
            c.velocity.density.params = read_params(rho["params"], "velocity.density.params");
        }
    }
    if (const auto ic = root["initial_condition"]) {
        check_keys(ic, "initial_condition", {"profile", "params", "components", "fiber"});
        auto& out = c.initial_condition;
        read(ic, "profile", "initial_condition", out.profile);
        out.params = read_params(ic["params"], "initial_condition.params");
        read_list(ic, "components", "initial_condition", out.components);
        if (const auto fib = ic["fiber"]) {
            if (!fib.IsSequence()) fail("initial_condition.fiber", "expected a list");
            for (std::size_t i = 0; i < fib.size(); ++i) {
                const std::string where = "initial_condition.fiber[" + std::to_string(i) + "]";
                const auto e = fib[i];
                check_keys(e, where, {"profile", "params", "components"});
                FiberComponentConfig fc{out.profile, out.params, out.components};
                read(e, "profile", where, fc.profile);
                // Parameters belong to a profile: an entry with its own profile does not take them.
                if (fc.profile != out.profile) fc.params.clear();
                if (e["params"]) fc.params = read_params(e["params"], where + ".params");
                if (e["components"]) {
                    fc.components.clear();
                    read_list(e, "components", where, fc.components);
                }
                out.fiber.push_back(fc);
            }
        }
    }
    if (const auto d = root["discretization"]) {
        check_keys(d, "discretization", {"reconstruction", "weno_epsilon", "velocity_order", "lie_form",
                                         "upwind_switch", "switch_width", "fiber_term", "density_order"});
        read(d, "reconstruction", "discretization", c.discretization.reconstruction);
        read(d, "weno_epsilon", "discretization", c.discretization.weno_epsilon);
        read(d, "velocity_order", "discretization", c.discretization.velocity_order);
        read(d, "lie_form", "discretization", c.discretization.lie_form);
        read(d, "upwind_switch", "discretization", c.discretization.upwind_switch);
        read(d, "switch_width", "discretization", c.discretization.switch_width);
        read(d, "fiber_term", "discretization", c.discretization.fiber_term);
        read(d, "density_order", "discretization", c.discretization.density_order);
    }
    if (const auto t = root["time"]) {
        check_keys(t, "time", {"method", "cfl", "scale_cfl_by_ssp", "dt", "final_time"});
        read(t, "method", "time", c.time.method);
        read(t, "cfl", "time", c.time.cfl);
        read(t, "scale_cfl_by_ssp", "time", c.time.scale_cfl_by_ssp);
        read(t, "dt", "time", c.time.dt);
        read(t, "final_time", "time", c.time.final_time);
    }
    if (const auto o = root["output"]) {
        check_keys(o, "output", {"directory", "diagnostics_every", "snapshots_every", "write_exact"});
        read(o, "directory", "output", c.output.directory);
        read(o, "diagnostics_every", "output", c.output.diagnostics_every);
        read(o, "snapshots_every", "output", c.output.snapshots_every);
        read(o, "write_exact", "output", c.output.write_exact);
    }
    if (const auto r = root["run"]) {
        check_keys(r, "run", {"ranks", "petsc_options"});
        read(r, "ranks", "run", c.run.ranks);
        if (const auto po = r["petsc_options"]) {
            if (!po.IsMap()) fail("run.petsc_options", "expected a mapping");
            for (const auto& kv : po) {
                std::string key = kv.first.as<std::string>();
                if (!key.empty() && key[0] == '-') key.erase(0, 1);
                if (!kv.second.IsScalar()) fail("run.petsc_options." + key, "expected a single value");
                c.run.petsc_options[key] = kv.second.Scalar();
            }
        }
    }
    validate(c);
    return c;
}

Config load_config(const std::string& path)
{
    std::ifstream in(path);
    if (!in) throw ConfigError("cannot open config file '" + path + "'");
    std::stringstream ss;
    ss << in.rdbuf();
    return parse_config(ss.str());
}

std::string to_yaml(const Config& c)
{
    std::ostringstream s;
    s.precision(17);
    auto params = [&](const Params& p, const char* indent) {
        if (p.empty()) {
            s << " {}\n";
            return;
        }
        s << "\n";
        for (const auto& [k, v] : p) s << indent << k << ": " << list(v) << "\n";
    };
    std::vector<Real> cells(c.mesh.cells.begin(), c.mesh.cells.end());
    s << "name: \"" << c.name << "\"\n";
    s << "mesh:\n  dim: " << c.mesh.dim << "\n  cells: " << list(cells) << "\n  lengths: " << list(c.mesh.lengths)
      << "\n  origin: " << list(c.mesh.origin) << "\n  boundary: [";
    for (std::size_t a = 0; a < c.mesh.boundary.size(); ++a) s << (a ? ", " : "") << c.mesh.boundary[a];
    s << "]\n  mapping: " << c.mesh.mapping << "\ninflow:\n  data: " << c.inflow.data << "\n  skew: " << c.inflow.skew << "\n";
    s << "form:\n  degree: " << c.form.degree << "\n  orientation: " << c.form.orientation
      << "\n  bundle: " << c.form.bundle << "\n  rank: " << c.form.rank
      << "\n  fiber_orientation: " << c.form.fiber_orientation << "\n";
    s << "velocity:\n  field: " << c.velocity.field << "\n  representation: " << c.velocity.representation
      << "\n  params:";
    params(c.velocity.params, "    ");
    s << "  density:\n    profile: " << c.velocity.density.profile << "\n    params:";
    params(c.velocity.density.params, "      ");
    s << "initial_condition:\n  profile: " << c.initial_condition.profile << "\n  params:";
    params(c.initial_condition.params, "    ");
    if (!c.initial_condition.components.empty())
        s << "  components: " << list(c.initial_condition.components) << "\n";
    if (!c.initial_condition.fiber.empty()) {
        s << "  fiber:\n";
        for (const auto& f : c.initial_condition.fiber) {
            s << "    - profile: " << f.profile << "\n      params:";
            params(f.params, "        ");
            if (!f.components.empty()) s << "      components: " << list(f.components) << "\n";
        }
    }
    s << "discretization:\n  reconstruction: " << c.discretization.reconstruction
      << "\n  weno_epsilon: " << c.discretization.weno_epsilon
      << "\n  velocity_order: " << c.discretization.velocity_order << "\n  lie_form: " << c.discretization.lie_form
      << "\n  upwind_switch: " << c.discretization.upwind_switch
      << "\n  switch_width: " << c.discretization.switch_width << "\n  fiber_term: " << c.discretization.fiber_term
      << "\n  density_order: " << c.discretization.density_order
      << "\n";
    s << "time:\n  method: " << c.time.method << "\n  cfl: " << c.time.cfl
      << "\n  scale_cfl_by_ssp: " << (c.time.scale_cfl_by_ssp ? "true" : "false") << "\n  dt: " << c.time.dt
      << "\n  final_time: " << c.time.final_time << "\n";
    s << "output:\n  directory: \"" << c.output.directory << "\"\n  diagnostics_every: " << c.output.diagnostics_every
      << "\n  snapshots_every: " << c.output.snapshots_every
      << "\n  write_exact: " << (c.output.write_exact ? "true" : "false") << "\n";
    s << "run:\n  ranks: " << c.run.ranks << "\n  petsc_options:";
    if (c.run.petsc_options.empty()) s << " {}\n";
    else {
        s << "\n";
        for (const auto& [k, v] : c.run.petsc_options) s << "    " << k << ": \"" << v << "\"\n";
    }
    return s.str();
}

} // namespace advectiondec
