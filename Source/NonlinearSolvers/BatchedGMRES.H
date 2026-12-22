/* Copyright 2026 The WarpX Community
 *
 * This file is part of WarpX.
 *
 * License: BSD-3-Clause-LBNL
 */
#ifndef WARPX_BATCHED_GMRES_H_
#define WARPX_BATCHED_GMRES_H_

#include "LinearSolver.H"

#include <AMReX_BLProfiler.H>
#include <AMReX_Print.H>
#include <AMReX_Utility.H>
#include <AMReX_Vector.H>

#include <cmath>
#include <limits>

/**
 * \brief Restarted, right-preconditioned GMRES that orthogonalizes against all
 *  previous Krylov vectors at once
 *
 *  This is the algorithm of amrex::GMRES (two passes of classical Gram-Schmidt,
 *  zero initial guess), so it takes the same iterations up to roundoff. It
 *  differs in how the vector operations are carried out: with amrex::GMRES
 *  every dot product is a reduction kernel per field component, a device
 *  synchronization and an MPI reduction of its own, which adds up to
 *  2*(it+1) of them in iteration `it`. Here each pass is one call of
 *  Vec::dotProducts() and one of Vec::incrementAll(), which handle several
 *  vectors per kernel and need a single MPI reduction.
 *
 *  The preconditioner must be a fixed linear operator during a solve.
 *
 *  \tparam Vec vector class; besides the operations used through LinOp, it
 *          needs dotProducts() and incrementAll() (see WarpXSolverVec.H)
 *  \tparam LinOp linear operator class (see LinearFunction.H)
 */
template <typename Vec, typename LinOp>
class BatchedGMRES : public LinearSolver<Vec,LinOp>
{
public:

    using RT = typename LinOp::RT; // double or float

    BatchedGMRES () = default;
    ~BatchedGMRES () override = default;

    // Prohibit Move and Copy operations
    BatchedGMRES (const BatchedGMRES&) = delete;
    BatchedGMRES& operator= (const BatchedGMRES&) = delete;
    BatchedGMRES (BatchedGMRES&&) noexcept = delete;
    BatchedGMRES& operator= (BatchedGMRES&&) noexcept = delete;

    void define (LinOp& linop) override { m_linop = &linop; }

    /** \brief Solve A x = b, starting from x = 0. See LinearSolver::solve() */
    void solve (Vec& a_sol, Vec const& a_rhs, RT a_tol_rel, RT a_tol_abs, int a_its=-1) override;

    void setVerbose (int v) override { m_verbose = v; }
    void setRestartLength (int rl) override { m_restart = rl; }
    void setMaxIters (int niters) override { m_maxiter = niters; }

    [[nodiscard]] int getNumIters () const override { return m_its; }
    //! 0 on convergence, 1 at the maximum iterations
    [[nodiscard]] int getStatus () const override { return m_status; }
    [[nodiscard]] bool converged () const override { return m_status == 0; }
    [[nodiscard]] RT getResidualNorm () const override { return m_res; }

private:

    //! Iterate until convergence, the restart length or the maximum iterations,
    //! starting from the residual in m_vv[0], and update the solution
    void cycle (Vec& a_sol, Vec& a_tmp_lhs, Vec& a_tmp_rhs, int a_maxiter);

    //! Make m_vv[it+1] orthogonal to m_vv[0..it]; the coefficients go into a_h
    void orthogonalize (int it, amrex::Vector<RT>& a_h);

    LinOp* m_linop = nullptr;
    int m_verbose = 0;
    int m_maxiter = 2000;
    int m_restart = 30;
    int m_its = 0;
    int m_status = -1;
    RT m_res = std::numeric_limits<RT>::max();
    RT m_rnorm0 = std::numeric_limits<RT>::max();
    RT m_rtol = RT(0);
    RT m_atol = RT(0);
    amrex::Vector<Vec> m_vv; // Krylov vectors, allocated as they are needed
};

template <typename Vec, typename LinOp>
void BatchedGMRES<Vec,LinOp>::solve (Vec& a_sol, Vec const& a_rhs,
                                     RT a_tol_rel, RT a_tol_abs, int a_its)
{
    BL_PROFILE("GMRES::solve()");
    AMREX_ALWAYS_ASSERT(m_linop != nullptr);

    auto const t0 = amrex::second();
    if (a_its < 0) { a_its = m_maxiter; }
    m_rtol = a_tol_rel;
    m_atol = a_tol_abs;
    m_its = 0;
    m_status = -1;

    Vec tmp_lhs = m_linop->makeVecLHS();
    Vec tmp_rhs = m_linop->makeVecRHS();
    m_vv.reserve(m_restart+1);
    m_vv.emplace_back(m_linop->makeVecRHS());

    m_linop->assign(m_vv[0], a_rhs);
    m_linop->setToZero(a_sol);
    cycle(a_sol, tmp_lhs, tmp_rhs, a_its);

    while (m_status == -1 && m_its < a_its) {
        // restart from the true residual
        m_linop->assign(tmp_lhs, a_sol);
        m_linop->apply(tmp_rhs, tmp_lhs);
        m_linop->linComb(m_vv[0], RT(1.0), a_rhs, RT(-1.0), tmp_rhs);
        cycle(a_sol, tmp_lhs, tmp_rhs, a_its);
    }
    if (m_status == -1) { m_status = 1; }

    m_vv.clear();

    if (m_verbose > 0) {
        amrex::Print() << "GMRES: Solve Time = " << amrex::second()-t0 << '\n';
    }
}

template <typename Vec, typename LinOp>
void BatchedGMRES<Vec,LinOp>::cycle (Vec& a_sol, Vec& a_tmp_lhs, Vec& a_tmp_rhs, int a_maxiter)
{
    BL_PROFILE("GMRES::cycle()");

    m_res = m_linop->norm2(m_vv[0]);
    if (m_its == 0) { m_rnorm0 = m_res; }
    if (m_res == RT(0.0)) {
        m_status = 0;
        return;
    }
    m_linop->scale(m_vv[0], RT(1.0)/m_res);

    auto const is_converged = [this] () {
        return (m_res < m_rnorm0*m_rtol) || (m_res < m_atol);
    };
    auto const print_residual = [this] () {
        amrex::Print() << "GMRES: iter = " << m_its
                       << ", residual = " << m_res << ", " << m_res/m_rnorm0
                       << " (rel.)\n";
    };

    m_status = is_converged() ? 0 : -1;

    // columns of the triangular factor R of the Hessenberg matrix, the Givens
    // rotations that produce it, and the rotated right-hand side
    amrex::Vector<amrex::Vector<RT>> r;
    amrex::Vector<RT> cc, ss, grs{m_res};

    int it = 0;
    while (it < m_restart && m_its < a_maxiter)
    {
        if (m_verbose > 1) { print_residual(); }
        if (m_status == 0) { break; }

        if (static_cast<int>(m_vv.size()) < it+2) {
            m_vv.emplace_back(m_linop->makeVecRHS());
        }

        m_linop->precond(a_tmp_lhs, m_vv[it]);
        m_linop->apply(m_vv[it+1], a_tmp_lhs);

        amrex::Vector<RT> h(it+1, RT(0.0));
        orthogonalize(it, h);

        RT const norm = m_linop->norm2(m_vv[it+1]);
        // the Krylov space holds the exact solution
        bool const happyend = (norm < RT((sizeof(RT) == 8) ? 1.e-99 : 1.e-30));
        if (!happyend) { m_linop->scale(m_vv[it+1], RT(1.0)/norm); }

        // apply the previous rotations to the new column, then a new one that
        // eliminates its subdiagonal element
        for (int j = 0; j < it; ++j) {
            RT const tmp = h[j];
            h[j]   = cc[j]*tmp    + ss[j]*h[j+1];
            h[j+1] = cc[j]*h[j+1] - ss[j]*tmp;
        }
        if (happyend) {
            grs.push_back(RT(0.0));
            m_res = RT(0.0);
        } else {
            RT const tt = std::sqrt(h[it]*h[it] + norm*norm);
            cc.push_back(h[it]/tt);
            ss.push_back(norm/tt);
            grs.push_back(-ss[it]*grs[it]);
            grs[it] *= cc[it];
            h[it] = tt;
            m_res = std::abs(grs[it+1]);
        }
        r.push_back(std::move(h));

        ++it;
        ++m_its;
        m_status = is_converged() ? 0 : -1;
        if (happyend) { break; }
    }

    if (m_verbose > 1 && (m_status != 0 || m_its >= a_maxiter)) { print_residual(); }

    if (it == 0) { return; }

    // back substitution, then x += P^{-1} V y
    BL_PROFILE("GMRES:build_solution()");
    for (int k = it-1; k >= 0; --k) {
        for (int j = k+1; j < it; ++j) { grs[k] -= r[j][k]*grs[j]; }
        grs[k] = (r[k][k] != RT(0.0)) ? grs[k]/r[k][k] : RT(0.0);
    }
    m_linop->setToZero(a_tmp_rhs);
    a_tmp_rhs.incrementAll(m_vv, it, grs);
    m_linop->precond(a_tmp_lhs, a_tmp_rhs);
    m_linop->increment(a_sol, a_tmp_lhs, RT(1.0));
}

template <typename Vec, typename LinOp>
void BatchedGMRES<Vec,LinOp>::orthogonalize (int const it, amrex::Vector<RT>& a_h)
{
    BL_PROFILE("GMRES::GramSchmidt");

    // the second pass removes what roundoff left behind in the first
    for (int pass = 0; pass < 2; ++pass) {
        amrex::Vector<RT> dots = m_vv[it+1].dotProducts(m_vv, it+1);
        for (int j = 0; j <= it; ++j) {
            a_h[j] += dots[j];
            dots[j] = -dots[j];
        }
        m_vv[it+1].incrementAll(m_vv, it+1, dots);
    }
}

#endif
