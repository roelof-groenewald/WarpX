/* Copyright 2026 The WarpX Community
 *
 * This file is part of WarpX.
 *
 * License: BSD-3-Clause-LBNL
 */
#ifndef WARPX_MULTI_COEF_ABEC_LAPLACIAN_H_
#define WARPX_MULTI_COEF_ABEC_LAPLACIAN_H_

#include <AMReX_Array.H>
#include <AMReX_BLProfiler.H>
#include <AMReX_LO_BCTYPES.H>
#include <AMReX_MFIter.H>
#include <AMReX_MLABecLaplacian.H>
#include <AMReX_MultiFab.H>
#include <AMReX_MultiFabUtil.H>
#include <AMReX_Vector.H>

/**
 * \brief amrex::MLABecLaplacian for several independent components that each
 *  have their own a coefficient (and b coefficients and boundary conditions)
 *
 *  amrex::MLABecLaplacian shares one a coefficient among all components.
 *  Solving for the components together, instead of one after the other, takes
 *  a single guard-cell exchange (and a single kernel) where separate solves
 *  need one per component, which is most of the cost on GPUs. The arithmetic is
 *  that of amrex::MLABecLaplacian, component by component.
 *
 *  Restrictions: one AMR level, Cartesian geometry, no overset mask, no hidden
 *  direction, no semi-coarsening, and at least one component and cell with a
 *  nonzero a coefficient (the operator is never treated as singular).
 */
class MultiCoefABecLaplacian : public amrex::MLABecLaplacian
{
public:

    MultiCoefABecLaplacian (const amrex::Geometry& a_geom, const amrex::BoxArray& a_grids,
                            const amrex::DistributionMapping& a_dmap,
                            const amrex::LPInfo& a_info, int a_ncomp)
        : amrex::MLABecLaplacian({a_geom}, {a_grids}, {a_dmap}, a_info, {}, a_ncomp)
    {
        AMREX_ALWAYS_ASSERT(a_geom.IsCartesian());
        for (int mglev = 0; mglev < m_num_mg_levels[0]; ++mglev) {
            m_acoefs.emplace_back(m_grids[0][mglev], m_dmap[0][mglev], a_ncomp, 0);
            m_acoefs.back().setVal(0.0);
        }
        setScalars(amrex::Real(1.0), amrex::Real(1.0));
        markChanged();
    }

    ~MultiCoefABecLaplacian () override = default;

    MultiCoefABecLaplacian (const MultiCoefABecLaplacian&) = delete;
    MultiCoefABecLaplacian& operator= (const MultiCoefABecLaplacian&) = delete;
    MultiCoefABecLaplacian (MultiCoefABecLaplacian&&) = delete;
    MultiCoefABecLaplacian& operator= (MultiCoefABecLaplacian&&) = delete;

    //! Set the a coefficient of one component from a single-component MultiFab
    void setCompACoeffs (int a_comp, const amrex::MultiFab& a_alpha)
    {
        amrex::MultiFab::Copy(m_acoefs[0], a_alpha, 0, a_comp, 1, 0);
        markChanged();
    }

    //! Set the b coefficients of one component from single-component MultiFabs
    void setCompBCoeffs (int a_comp,
                         const amrex::Array<amrex::MultiFab const*, AMREX_SPACEDIM>& a_beta)
    {
        for (int idim = 0; idim < AMREX_SPACEDIM; ++idim) {
            amrex::MultiFab::Copy(m_b_coeffs[0][0][idim], *a_beta[idim], 0, a_comp, 1, 0);
        }
        markChanged();
    }

    void update () override
    {
        amrex::MLABecLaplacian::update();
        averageDownA();
    }

    void prepareForSolve () override
    {
        amrex::MLABecLaplacian::prepareForSolve();
        averageDownA();
    }

    [[nodiscard]] bool isSingular (int /*amrlev*/) const override { return false; }
    [[nodiscard]] bool isBottomSingular () const override { return false; }

    //! out = L(in)
    void Fapply (int amrlev, int mglev, amrex::MultiFab& out, const amrex::MultiFab& in) const override
    {
        BL_PROFILE("MultiCoefABecLaplacian::Fapply()");
        applyOrResidual(amrlev, mglev, out, in, nullptr);
    }

    //! resid = b - L(in)
    void applyResidual (int amrlev, int mglev, amrex::MultiFab& resid, amrex::MultiFab& in,
                        const amrex::MultiFab& b, BCMode bc_mode, StateMode s_mode,
                        const amrex::MLMGBndry* bndry=nullptr) const override
    {
        BL_PROFILE("MultiCoefABecLaplacian::applyResidual()");
        applyBC(amrlev, mglev, in, bc_mode, s_mode, bndry);
        applyOrResidual(amrlev, mglev, resid, in, &b);
    }

    //! Half a sweep of red-black Gauss-Seidel
    void Fsmooth (int amrlev, int mglev, amrex::MultiFab& sol, const amrex::MultiFab& rhs,
                  int redblack) const override;

    //! a_out = L(a_in), or a_rhs - L(a_in) if a_rhs is given
    void applyOrResidual (int amrlev, int mglev, amrex::MultiFab& a_out,
                          const amrex::MultiFab& a_in, const amrex::MultiFab* a_rhs) const;

    //! These would act on the unused a coefficient of the base class
    void normalize (int, int, amrex::MultiFab&) const override
    {
        amrex::Abort("MultiCoefABecLaplacian: only the smoother is supported as bottom solver");
    }
    [[nodiscard]] bool supportNSolve () const override { return false; }

    //! Lets amrex::MLMG run without waiting for the GPU after every kernel: the
    //! functions here do not read GPU results on the host or make temporaries.
    //! AMReX's own operators return true for their exact class only.
    [[nodiscard]] bool supportsNoGpuSync () const override { return true; }

private:

    //! The a coefficient of the base class is not used, but setting it makes
    //! the base class update the coarse levels before the next solve
    void markChanged () { setACoeffs(0, amrex::Real(1.0)); }

    void averageDownA ()
    {
        for (int mglev = 1; mglev < m_num_mg_levels[0]; ++mglev) {
            amrex::average_down(m_acoefs[mglev-1], m_acoefs[mglev], 0, getNComp(),
                                mg_coarsen_ratio_vec[mglev-1]);
        }
    }

    amrex::Vector<amrex::MultiFab> m_acoefs; //!< per multigrid level, one a per component
};

inline void
MultiCoefABecLaplacian::applyOrResidual (int amrlev, int mglev, amrex::MultiFab& a_out,
                                         const amrex::MultiFab& a_in, const amrex::MultiFab* a_rhs) const
{
    using namespace amrex;

    const auto dxinv = m_geom[amrlev][mglev].InvCellSizeArray();
    const Real ascalar = m_a_scalar;
    const Real bscalar = m_b_scalar;
    const bool residual = (a_rhs != nullptr);
    const MultiFab& rhs = residual ? *a_rhs : a_in; // not read without a_rhs
    const MultiFab& acoef = m_acoefs[mglev];
    const auto& bcoef = m_b_coeffs[amrlev][mglev];
    const int ncomp = getNComp();

#ifdef AMREX_USE_GPU
    // one kernel for all boxes and components
    const auto& xma = a_in.const_arrays();
    const auto& yma = a_out.arrays();
    const auto& rma = rhs.const_arrays();
    const auto& ama = acoef.const_arrays();
    AMREX_D_TERM(const auto& bxma = bcoef[0].const_arrays();,
                 const auto& byma = bcoef[1].const_arrays();,
                 const auto& bzma = bcoef[2].const_arrays(););
    ParallelFor(a_out, IntVect(0), ncomp,
    [=] AMREX_GPU_DEVICE (int box_no, int i, int j, int k, int n) noexcept
    {
        Array4<Real const> const a(ama[box_no], n);
        mlabeclap_adotx(i,j,k,n, yma[box_no], xma[box_no], a,
                        AMREX_D_DECL(bxma[box_no],byma[box_no],bzma[box_no]),
                        dxinv, ascalar, bscalar);
        if (residual) {
            yma[box_no](i,j,k,n) = rma[box_no](i,j,k,n) - yma[box_no](i,j,k,n);
        }
    });
    if (!Gpu::inNoSyncRegion()) { Gpu::streamSynchronize(); }
#else
#ifdef AMREX_USE_OMP
#pragma omp parallel
#endif
    for (MFIter mfi(a_out, TilingIfNotGPU()); mfi.isValid(); ++mfi)
    {
        const Box& bx = mfi.tilebox();
        const auto& x = a_in.const_array(mfi);
        const auto& y = a_out.array(mfi);
        const auto& r = rhs.const_array(mfi);
        AMREX_D_TERM(const auto& bxfab = bcoef[0].const_array(mfi);,
                     const auto& byfab = bcoef[1].const_array(mfi);,
                     const auto& bzfab = bcoef[2].const_array(mfi););
        for (int n = 0; n < ncomp; ++n) {
            const auto& a = acoef.const_array(mfi, n);
            if (residual) {
                AMREX_LOOP_3D(bx, i, j, k,
                {
                    mlabeclap_adotx(i,j,k,n, y, x, a, AMREX_D_DECL(bxfab,byfab,bzfab),
                                    dxinv, ascalar, bscalar);
                    y(i,j,k,n) = r(i,j,k,n) - y(i,j,k,n);
                });
            } else {
                AMREX_LOOP_3D(bx, i, j, k,
                {
                    mlabeclap_adotx(i,j,k,n, y, x, a, AMREX_D_DECL(bxfab,byfab,bzfab),
                                    dxinv, ascalar, bscalar);
                });
            }
        }
    }
#endif
}

inline void
MultiCoefABecLaplacian::Fsmooth (int amrlev, int mglev, amrex::MultiFab& sol,
                                 const amrex::MultiFab& rhs, int redblack) const
{
    using namespace amrex;
    BL_PROFILE("MultiCoefABecLaplacian::Fsmooth()");

    AMREX_ALWAYS_ASSERT(m_use_gauss_seidel);
    if (mglev > 0) {
        AMREX_ALWAYS_ASSERT(mg_coarsen_ratio_vec[mglev-1] == IntVect(mg_coarsen_ratio));
    }

    // Both indexed by orientation (all low faces, then all high ones), and
    // passed to the kernel in the order amrex::MLABecLaplacian does
    const auto& mm = m_maskvals [amrlev][mglev];
    const auto& ff = m_undrrelxr[amrlev][mglev];
    OrientationIter oitr;
    AMREX_D_TERM(const auto& ff0 = ff[oitr()]; ++oitr; const auto& ff1 = ff[oitr()]; ++oitr;,
                 const auto& ff2 = ff[oitr()]; ++oitr; const auto& ff3 = ff[oitr()]; ++oitr;,
                 const auto& ff4 = ff[oitr()]; ++oitr; const auto& ff5 = ff[oitr()]; ++oitr;)

    const Real* h = m_geom[amrlev][mglev].CellSize();
    AMREX_D_TERM(const Real dhx = m_b_scalar/(h[0]*h[0]);,
                 const Real dhy = m_b_scalar/(h[1]*h[1]);,
                 const Real dhz = m_b_scalar/(h[2]*h[2]);)
    const Real alpha = m_a_scalar;
    const MultiFab& acoef = m_acoefs[mglev];
    const auto& bcoef = m_b_coeffs[amrlev][mglev];
    const int ncomp = getNComp();

#ifdef AMREX_USE_GPU
    // one kernel for all boxes and components
    AMREX_D_TERM(const auto& m0 = mm[0].const_arrays(); const auto& m1 = mm[1].const_arrays();,
                 const auto& m2 = mm[2].const_arrays(); const auto& m3 = mm[3].const_arrays();,
                 const auto& m4 = mm[4].const_arrays(); const auto& m5 = mm[5].const_arrays();)
    AMREX_D_TERM(const auto& f0 = ff0.const_arrays(); const auto& f1 = ff1.const_arrays();,
                 const auto& f2 = ff2.const_arrays(); const auto& f3 = ff3.const_arrays();,
                 const auto& f4 = ff4.const_arrays(); const auto& f5 = ff5.const_arrays();)
    const auto& solma = sol.arrays();
    const auto& rhsma = rhs.const_arrays();
    const auto& ama = acoef.const_arrays();
    AMREX_D_TERM(const auto& bxma = bcoef[0].const_arrays();,
                 const auto& byma = bcoef[1].const_arrays();,
                 const auto& bzma = bcoef[2].const_arrays();)
    ParallelForRedBlack(sol, ncomp, redblack,
    [=] AMREX_GPU_DEVICE (int box_no, int i, int j, int k, int n) noexcept
    {
        Box const vbx(ama[box_no]);
        Array4<Real const> const a(ama[box_no], n);
        abec_gsrb(i,j,k,n, solma[box_no], rhsma[box_no], alpha, a,
                  AMREX_D_DECL(dhx, dhy, dhz),
                  AMREX_D_DECL(bxma[box_no],byma[box_no],bzma[box_no]),
                  AMREX_D_DECL(m0[box_no],m2[box_no],m4[box_no]),
                  AMREX_D_DECL(m1[box_no],m3[box_no],m5[box_no]),
                  AMREX_D_DECL(f0[box_no],f2[box_no],f4[box_no]),
                  AMREX_D_DECL(f1[box_no],f3[box_no],f5[box_no]),
                  vbx, redblack);
    });
    if (!Gpu::inNoSyncRegion()) { Gpu::streamSynchronize(); }
#else
#ifdef AMREX_USE_OMP
#pragma omp parallel
#endif
    for (MFIter mfi(sol, TilingIfNotGPU()); mfi.isValid(); ++mfi)
    {
        const Box& tbx = mfi.tilebox();
        const Box& vbx = mfi.validbox();
        const auto& s = sol.array(mfi);
        const auto& r = rhs.const_array(mfi);
        AMREX_D_TERM(const auto& m0 = mm[0].const_array(mfi); const auto& m1 = mm[1].const_array(mfi);,
                     const auto& m2 = mm[2].const_array(mfi); const auto& m3 = mm[3].const_array(mfi);,
                     const auto& m4 = mm[4].const_array(mfi); const auto& m5 = mm[5].const_array(mfi);)
        AMREX_D_TERM(const auto& f0 = ff0.const_array(mfi); const auto& f1 = ff1.const_array(mfi);,
                     const auto& f2 = ff2.const_array(mfi); const auto& f3 = ff3.const_array(mfi);,
                     const auto& f4 = ff4.const_array(mfi); const auto& f5 = ff5.const_array(mfi);)
        AMREX_D_TERM(const auto& bxfab = bcoef[0].const_array(mfi);,
                     const auto& byfab = bcoef[1].const_array(mfi);,
                     const auto& bzfab = bcoef[2].const_array(mfi);)
        for (int n = 0; n < ncomp; ++n) {
            const auto& a = acoef.const_array(mfi, n);
            AMREX_LOOP_3D(tbx, i, j, k,
            {
                abec_gsrb(i,j,k,n, s, r, alpha, a,
                          AMREX_D_DECL(dhx, dhy, dhz),
                          AMREX_D_DECL(bxfab, byfab, bzfab),
                          AMREX_D_DECL(m0,m2,m4), AMREX_D_DECL(m1,m3,m5),
                          AMREX_D_DECL(f0,f2,f4), AMREX_D_DECL(f1,f3,f5),
                          vbx, redblack);
            });
        }
    }
#endif
}

#endif
