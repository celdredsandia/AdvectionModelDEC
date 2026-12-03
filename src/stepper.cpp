#include "advectiondec/stepper.hpp"

#include <limits>
#include <stdexcept>

#include <declib/forms/form_space.hpp>
#include <petscvec.h>

namespace advectiondec {

ShuOsherRK::ShuOsherRK(std::string name, int order, std::vector<std::vector<Real>> alpha,
                       std::vector<std::vector<Real>> beta)
    : name_(std::move(name)), order_(order), alpha_(std::move(alpha)), beta_(std::move(beta))
{
    const std::size_t s = alpha_.size();
    if (s == 0 || beta_.size() != s) throw std::invalid_argument(name_ + ": alpha and beta need the same stages");
    for (std::size_t i = 0; i < s; ++i)
        if (alpha_[i].size() != i + 1 || beta_[i].size() != i + 1)
            throw std::invalid_argument(name_ + ": stage " + std::to_string(i + 1) + " needs " + std::to_string(i + 1) +
                                        " coefficients");
    c_.assign(s, 0);
    for (std::size_t i = 1; i < s; ++i)
        for (std::size_t j = 0; j <= i - 1; ++j) c_[i] += alpha_[i - 1][j] * c_[j] + beta_[i - 1][j];
    // SSP coefficient, if every coefficient is non-negative.
    Real C = std::numeric_limits<Real>::infinity();
    bool ssp = true;
    for (std::size_t i = 0; i < s; ++i)
        for (std::size_t j = 0; j <= i; ++j) {
            const Real a = alpha_[i][j], b = beta_[i][j];
            if (a < 0 || b < 0) ssp = false;
            if (b > 0) C = std::min(C, a / b);
        }
    ssp_ = ssp ? C : 0;
}

void ShuOsherRK::step(RightHandSide& F, declib::Form& u, Real t, Real dt)
{
    const int s = stages();
    const auto& V = u.space();
    std::vector<declib::Form> U, K;
    U.reserve(s + 1);
    K.reserve(s);
    U.push_back(u.copy());
    for (int i = 1; i <= s; ++i) {
        K.push_back(V.zeros());
        F.evaluate(U[i - 1], t + c_[i - 1] * dt, K[i - 1]);
        declib::Form next = V.zeros();
        for (int j = 0; j < i; ++j) {
            const Real a = alpha_[i - 1][j], b = beta_[i - 1][j];
            if (a != 0) next.axpy(a, U[j]);
            if (b != 0) next.axpy(dt * b, K[j]);
        }
        U.push_back(std::move(next));
    }
    u = std::move(U[s]);
}

std::unique_ptr<TimeStepper> make_stepper(const std::string& name)
{
    if (name == "forward_euler") return std::make_unique<ShuOsherRK>(name, 1, std::vector<std::vector<Real>>{{1}},
                                                                     std::vector<std::vector<Real>>{{1}});
    if (name == "ssprk22")
        return std::make_unique<ShuOsherRK>(name, 2, std::vector<std::vector<Real>>{{1}, {0.5, 0.5}},
                                            std::vector<std::vector<Real>>{{1}, {0, 0.5}});
    if (name == "ssprk33")
        return std::make_unique<ShuOsherRK>(name, 3,
                                            std::vector<std::vector<Real>>{{1}, {0.75, 0.25}, {1.0 / 3, 0, 2.0 / 3}},
                                            std::vector<std::vector<Real>>{{1}, {0, 0.25}, {0, 0, 2.0 / 3}});
    throw std::invalid_argument("unknown time method '" + name + "' (known: forward_euler, ssprk22, ssprk33)");
}

} // namespace advectiondec
