/* Copyright 2026 The WarpX Community
 *
 * This file is part of WarpX.
 *
 * Authors: Roelof Groenewald (Realta Fusion)
 *
 * License: BSD-3-Clause-LBNL
 */
#ifndef DARWIN_MLMG_PC_H_
#define DARWIN_MLMG_PC_H_

#include "EmbeddedBoundary/Enabled.H"
#include "Fields.H"
#include "MultiCoefABecLaplacian.H"
#include "Utils/TextMsg.H"
#include "Preconditioner.H"

#include <AMReX.H>
#include <AMReX_Array.H>
#include <AMReX_GpuControl.H>
#include <AMReX_MLABecLaplacian.H>
#include <AMReX_MLLinOp.H>
#include <AMReX_MLMG.H>
#include <AMReX_MultiFab.H>
#include <AMReX_ParmParse.H>
#include <AMReX_Vector.H>

#include <memory>

/**
 * \brief Factored-Laplacian multigrid preconditioner for the semi-implicit
 *  Darwin solver's GMRES iteration.
 *
 *  The Darwin field operator applied to the auxiliary variable Z is
 *      A(Z) = nabla^4(Z) + curl(chi curl(Z)),
 *  with chi = (2 mu0/dt) x the mass-matrix response, a 3x3 tensor at every
 *  point (e.g. anisotropic in a magnetized plasma). On the solenoidal
 *  subspace (div Z = 0) the plasma-response term for a constant, isotropic
 *  chi = chi*I would reduce to -chi nabla^2(Z), giving the exact factorization
 *      A = (-nabla^2)(-nabla^2 + chi).
 *  This preconditioner instead keeps only the tensor's diagonal (chi_xx,
 *  chi_yy, chi_zz), which need not be equal, and applies that factorization
 *  component-wise: a shared Poisson solve for all three components, followed
 *  by a per-component Helmholtz solve with chi_ii(x) as that component's
 *  MLABecLaplacian acoef. This is a heuristic beyond the constant-isotropic
 *  derivation above (chi_ii(x) varying in space means the curl no longer
 *  decouples exactly this way), but it is only ever used as a preconditioner
 *  (see below). The off-diagonal terms (e.g. Hall-like coupling from a
 *  background field) are completely dropped.
 *
 *  Z is B-staggered while MLABecLaplacian is cell-centered, so each vector
 *  component is collocated onto the cell-centered grid by index
 *  identification (node i -> cell i, a half-cell shift in the component's
 *  nodal dimension), solved, and mapped back the same way. Deliberately NOT
 *  averaged: pair-averaging multiplies the nodal-dimension Nyquist modes by
 *  cos(k dx/2) = 0, making the preconditioner exactly singular on those planes.
 *
 *  At conducting (PEC) walls, Z obeys the B-type image symmetry: the
 *  wall-normal component (nodal in the wall-normal direction) is odd and the
 *  tangential components (cell-centered in that direction) are even. The
 *  cell-centered solves therefore use homogeneous Dirichlet conditions for the
 *  former and homogeneous Neumann conditions for the latter, which is why each
 *  component has its own Poisson operator, and the result is projected onto
 *  the constrained wall degrees of freedom (see SemiImplicitDarwin::ApplyPECtoZ).
 *
 *  With an embedded boundary (EB), the Z values on the faces masked by the
 *  EB update flags of B are not unknowns of the solve. These faces, mapped
 *  to the cell-centered grid with the same index identification as Z, get a
 *  large acoef in both solves, which holds the solution near zero there.
 *  The condition at each face of the staircase wall (between a masked and an
 *  unmasked cell) is then set by the bcoef on that face, following the same
 *  rule as at PEC walls: the component of Z that is nodal in the direction
 *  normal to the face keeps bcoef = 1 (Dirichlet, against the masked cell),
 *  the other components get bcoef = 0 (homogeneous Neumann). The Neumann
 *  faces make the Poisson solve singular in the plasma region, so it gets a
 *  small acoef there. The result is zeroed on the masked faces (see
 *  SemiImplicitDarwin::ApplyEBtoZ).
 *
 *  With combined = 1, the solves for the three components are done as one
 *  three-component solve (see MultiCoefABecLaplacian). The result is the same,
 *  with a third of the guard-cell exchanges and kernels.
 *
 *  The MLMG solves run a fixed number of V-cycles (max_iter) so the
 *  preconditioner is a fixed linear operator across a GMRES solve.
 */

template <class T, class Ops>
class DarwinMLMGPC : public Preconditioner<T,Ops>
{
    public:

        using RT = typename T::value_type;

        /**
         * \brief Default constructor
         */
        DarwinMLMGPC () = default;

        /**
         * \brief Default destructor
         */
        ~DarwinMLMGPC () override = default;

        // Prohibit move and copy operations
        DarwinMLMGPC (const DarwinMLMGPC&) = delete;
        DarwinMLMGPC& operator= (const DarwinMLMGPC&) = delete;
        DarwinMLMGPC (DarwinMLMGPC&&) noexcept = delete;
        DarwinMLMGPC& operator= (DarwinMLMGPC&&) noexcept = delete;

        /**
         * \brief Define the preconditioner
         */
        void Define (const T&, Ops*) override;

        /**
         * \brief Update the preconditioner: refresh chi_xx(x), chi_yy(x),
         *  chi_zz(x) from the freshly deposited mass matrices (via
         *  Ops::ComputeScaledMassMatrixCC).
         */
        void Update () override;

        /**
         * \brief Apply (approximately solve) the preconditioner given a RHS:
         *  per Z component, collocate onto cell centers, solve
         *  (-nabla^2) y = b then (-nabla^2 + chi_ii) x = y with fixed-cycle
         *  MLMG, and map back to the B-staggering.
         */
        void Apply (T&, const T&) override;

        /**
         * \brief Print parameters
         */
        void printParameters () const override;

        /**
         * \brief Check if this preconditioner has been defined.
         */
        [[nodiscard]] inline bool IsDefined () const override { return m_is_defined; }

        /**
         * \brief Fill the EB penalty and the coefficients of both solves
         *  from the EB update flags of B
         */
        void ComputeEBCoefficients ();

        /**
         * \brief Set the coefficients of both solves for the directional
         *  preconditioner (chi_pairing = 3) from chi_xx, chi_yy, chi_zz
         */
        void UpdateDirectionalCoefficients ();

    protected:

        bool m_is_defined = false;

        bool m_verbose = false;
        bool m_bottom_verbose = false;
        int m_chi_pairing = 0;
        RT m_tau_factor = RT(1.0);
        bool m_agglomeration = true;
        bool m_consolidation = true;
        bool m_combined = false;

        // Smoothing sweeps before and after the coarse-level correction, and
        // on the coarsest level
        int m_pre_smooth = 2;
        int m_post_smooth = 2;
        int m_final_smooth = 8;

        int m_max_iter = 2;
        int m_max_coarsening_level = 30;

        // Zero by default, so that the solve performs a fixed number of iterations,
        // and the preconditioner is thus a fixed linear operator, as required by GMRES.
        RT m_atol = 0.0;
        RT m_rtol = 0.0;

        // With an embedded boundary: acoef on the masked faces, and acoef of
        // the Poisson solve elsewhere, in units of sum_d 1/dx_d^2 (the scale
        // of the Laplacian diagonal). GMRES iteration counts were found to be
        // insensitive to both values over at least two orders of magnitude.
        static constexpr RT m_eb_penalty = RT(1.0e2);
        static constexpr RT m_eb_poisson_reg = RT(1.0e-3);
        bool m_has_eb = false;
        bool m_eb_coefs_set = false;

        Ops* m_ops = nullptr;

        amrex::Geometry m_geom;
        amrex::BoxArray m_grids;
        amrex::DistributionMapping m_dmap;

        /**
         * \brief Cell-centered diagonal susceptibility components chi_xx,
         *  chi_yy, chi_zz, refreshed in Update().
         */
        amrex::MultiFab m_chi_cc[3];

        /**
         * \brief Cell-centered EB penalty per Z component, added to the
         *  Helmholtz acoef: m_eb_penalty * sum_d 1/dx_d^2 where the face is
         *  masked by the EB update flags of B, zero elsewhere. Only defined
         *  with an embedded boundary.
         */
        amrex::MultiFab m_eb_penalty_cc[3];

        /**
         * \brief Per Z component: acoef of the Poisson solve with an EB, and
         *  the face-centered bcoef shared by both solves.
         */
        amrex::MultiFab m_eb_poisson_acoef_cc[3];
        amrex::Array<amrex::MultiFab, AMREX_SPACEDIM> m_eb_bcoef[3];

        /**
         * \brief Cell-centered scratch shared by the per-component solves
         *  (or with all three components, for the combined solves):
         *  RHS, intermediate (Poisson) solution, and final (Helmholtz)
         *  solution. The final solution carries one guard layer for the map
         *  back to the B-staggering (the top node plane in the nodal
         *  dimension reads the periodic image).
         */
        amrex::MultiFab m_rhs_cc, m_mid_cc, m_sol_cc;

        std::unique_ptr<amrex::LPInfo> m_info;
        std::unique_ptr<amrex::MLABecLaplacian> m_poisson[3];
        std::unique_ptr<amrex::MLABecLaplacian> m_helmholtz[3];
        std::unique_ptr<amrex::MLMG> m_poisson_mg[3];
        std::unique_ptr<amrex::MLMG> m_helmholtz_mg[3];

        // The same for all three components together
        std::unique_ptr<MultiCoefABecLaplacian> m_poisson_all;
        std::unique_ptr<MultiCoefABecLaplacian> m_helmholtz_all;
        std::unique_ptr<amrex::MLMG> m_poisson_all_mg;
        std::unique_ptr<amrex::MLMG> m_helmholtz_all_mg;

        void setupMLMG (amrex::MLMG& a_mg) const;

        //! Set the coefficients of both kinds of operators for one component
        void setCoeffs (amrex::MLABecLaplacian* a_op, MultiCoefABecLaplacian* a_op_all, int a_comp,
                        const amrex::MultiFab& a_acoef);
        void setCoeffs (amrex::MLABecLaplacian* a_op, MultiCoefABecLaplacian* a_op_all, int a_comp,
                        const amrex::Array<amrex::MultiFab const*, AMREX_SPACEDIM>& a_bcoef);

        /**
         * \brief Read parameters
         */
        void readParameters ();

    private:

};

template <class T, class Ops>
void DarwinMLMGPC<T,Ops>::printParameters () const
{
    using namespace amrex;
    auto pc_name = getEnumNameString(PreconditionerType::pc_darwin_mlmg);
    Print() << pc_name << " verbose:              " << (m_verbose?"true":"false") << "\n";
    Print() << pc_name << " bottom verbose:       " << (m_bottom_verbose?"true":"false") << "\n";
    Print() << pc_name << " chi pairing (test):   " << m_chi_pairing << "\n";
    if (m_chi_pairing == 3) {
        Print() << pc_name << " tau factor:           " << m_tau_factor << "\n";
    }
    Print() << pc_name << " max iter (V-cycles):  " << m_max_iter << "\n";
    Print() << pc_name << " agglomeration:        " << m_agglomeration << "\n";
    Print() << pc_name << " consolidation:        " << m_consolidation << "\n";
    Print() << pc_name << " max_coarsening_level: " << m_max_coarsening_level << "\n";
    Print() << pc_name << " combined components:  " << m_combined << "\n";
    Print() << pc_name << " smoothing sweeps:     " << m_pre_smooth << " pre, " << m_post_smooth
            << " post, " << m_final_smooth << " on the coarsest level\n";
    Print() << pc_name << " absolute tolerance:   " << m_atol << "\n";
    Print() << pc_name << " relative tolerance:   " << m_rtol << "\n";
}

template <class T, class Ops>
void DarwinMLMGPC<T,Ops>::readParameters ()
{
    const amrex::ParmParse pp(amrex::getEnumNameString(PreconditionerType::pc_darwin_mlmg));
    pp.query("verbose", m_verbose);
    pp.query("bottom_verbose", m_bottom_verbose);
    pp.query("chi_pairing", m_chi_pairing);
    pp.query("tau_factor", m_tau_factor);
    pp.query("max_iter", m_max_iter);
    pp.query("agglomeration", m_agglomeration);
    pp.query("consolidation", m_consolidation);
    pp.query("max_coarsening_level", m_max_coarsening_level);
    pp.query("combined", m_combined);
    pp.query("pre_smooth", m_pre_smooth);
    pp.query("post_smooth", m_post_smooth);
    pp.query("final_smooth", m_final_smooth);
    pp.query("absolute_tolerance", m_atol);
    pp.query("relative_tolerance", m_rtol);
}

template <class T, class Ops>
void DarwinMLMGPC<T,Ops>::setupMLMG (amrex::MLMG& a_mg) const
{
    a_mg.setFixedIter(m_max_iter);
    // A Krylov bottom solver stops on a tolerance, making the preconditioner
    // nonlinear; smoothing keeps it a fixed linear operator, as GMRES requires.
    a_mg.setBottomSolver(amrex::BottomSolver::smoother);
    a_mg.setPreSmooth(m_pre_smooth);
    a_mg.setPostSmooth(m_post_smooth);
    a_mg.setFinalSmooth(m_final_smooth);
    a_mg.setVerbose(static_cast<int>(m_verbose));
    a_mg.setBottomVerbose(static_cast<int>(m_bottom_verbose));
    a_mg.setNoGpuSync(true);
}

template <class T, class Ops>
void DarwinMLMGPC<T,Ops>::setCoeffs (amrex::MLABecLaplacian* a_op, MultiCoefABecLaplacian* a_op_all,
                                     int a_comp, const amrex::MultiFab& a_acoef)
{
    if (m_combined) { a_op_all->setCompACoeffs(a_comp, a_acoef); }
    else            { a_op->setACoeffs(0, a_acoef); }
}

template <class T, class Ops>
void DarwinMLMGPC<T,Ops>::setCoeffs (amrex::MLABecLaplacian* a_op, MultiCoefABecLaplacian* a_op_all,
                                     int a_comp,
                                     const amrex::Array<amrex::MultiFab const*, AMREX_SPACEDIM>& a_bcoef)
{
    if (m_combined) { a_op_all->setCompBCoeffs(a_comp, a_bcoef); }
    else            { a_op->setBCoeffs(0, a_bcoef); }
}

template <class T, class Ops>
void DarwinMLMGPC<T,Ops>::Define ( const T& a_U,
                                   Ops* const a_ops )
{
    BL_PROFILE("DarwinMLMGPC::Define()");
    using namespace amrex;

    WARPX_ALWAYS_ASSERT_WITH_MESSAGE(
        !IsDefined(),
        "DarwinMLMGPC::Define() called on defined object" );
    WARPX_ALWAYS_ASSERT_WITH_MESSAGE(
        (a_ops != nullptr),
        "DarwinMLMGPC::Define(): a_ops is nullptr" );
    WARPX_ALWAYS_ASSERT_WITH_MESSAGE(
        a_U.getArrayVecType()==warpx::fields::FieldType::Bfield_fp,
        "DarwinMLMGPC::Define() must be called with a B-staggered solver vector");

    m_ops = a_ops;
    readParameters();

    WARPX_ALWAYS_ASSERT_WITH_MESSAGE(
        m_ops->numAMRLevels() == 1,
        "DarwinMLMGPC::Define(): only a single AMR level is supported");

    const auto& u_mfarrvec = a_U.getArrayVec();
    m_geom = m_ops->GetGeometry(0);
    m_dmap = u_mfarrvec[0][0]->DistributionMap();
    m_grids = u_mfarrvec[0][0]->boxArray();
    m_grids.enclosedCells();

    m_info = std::make_unique<LPInfo>();
    m_info->setAgglomeration(m_agglomeration);
    m_info->setConsolidation(m_consolidation);
    m_info->setMaxCoarseningLevel(m_max_coarsening_level);

    m_has_eb = EB::enabled();
    WARPX_ALWAYS_ASSERT_WITH_MESSAGE(
        !m_combined || m_has_eb || m_chi_pairing == 3,
        "pc_darwin_mlmg.combined = 1 needs an embedded boundary or chi_pairing = 3: "
        "otherwise the first solve has no a coefficient, and can be singular");

    // The Darwin solver supports periodic boundaries and conducting (PEC)
    // walls (see SemiImplicitDarwin::Define()). At a wall, the component of Z
    // that is nodal in the wall-normal direction is the wall-normal one (odd
    // image symmetry, Dirichlet) and the others are tangential (even image
    // symmetry, Neumann), so the boundary conditions differ per component.
    Vector<Array<LinOpBCType, AMREX_SPACEDIM>> all_bc_lo, all_bc_hi;
    for (int comp = 0; comp < 3; ++comp) {
        const IntVect z_nodal = u_mfarrvec[0][comp]->ixType().toIntVect();
        Array<LinOpBCType, AMREX_SPACEDIM> bc_lo, bc_hi;
        for (int idim = 0; idim < AMREX_SPACEDIM; ++idim) {
            if (m_geom.isPeriodic(idim)) {
                bc_lo[idim] = LinOpBCType::Periodic;
                bc_hi[idim] = LinOpBCType::Periodic;
            } else {
                WARPX_ALWAYS_ASSERT_WITH_MESSAGE(
                    m_ops->HasPEC(),
                    "DarwinMLMGPC::Define(): only periodic and PEC boundaries are supported");
                bc_lo[idim] = (z_nodal[idim] == 1) ? LinOpBCType::Dirichlet : LinOpBCType::Neumann;
                bc_hi[idim] = bc_lo[idim];
            }
        }

        all_bc_lo.push_back(bc_lo);
        all_bc_hi.push_back(bc_hi);
        if (m_combined) { continue; }

        m_poisson[comp] = std::make_unique<MLABecLaplacian>(
            Vector<Geometry>{m_geom}, Vector<BoxArray>{m_grids},
            Vector<DistributionMapping>{m_dmap}, *m_info);
        m_poisson[comp]->setDomainBC(bc_lo, bc_hi);
        m_poisson[comp]->setLevelBC(0, nullptr);
        // With an EB, the Poisson solve gets an acoef (set in Update())
        m_poisson[comp]->setScalars(RT((m_has_eb || m_chi_pairing == 3) ? 1.0 : 0.0), RT(1.0));
        m_poisson[comp]->setACoeffs(0, RT(0.0));
        m_poisson[comp]->setBCoeffs(0, RT(1.0));

        // One Helmholtz operator per diagonal chi component.
        m_helmholtz[comp] = std::make_unique<MLABecLaplacian>(
            Vector<Geometry>{m_geom}, Vector<BoxArray>{m_grids},
            Vector<DistributionMapping>{m_dmap}, *m_info);
        m_helmholtz[comp]->setDomainBC(bc_lo, bc_hi);
        m_helmholtz[comp]->setLevelBC(0, nullptr);
        m_helmholtz[comp]->setScalars(RT(1.0), RT(1.0));
        m_helmholtz[comp]->setACoeffs(0, RT(0.0)); // chi(x) set in Update()
        m_helmholtz[comp]->setBCoeffs(0, RT(1.0));

        m_poisson_mg[comp] = std::make_unique<MLMG>(*m_poisson[comp]);
        m_helmholtz_mg[comp] = std::make_unique<MLMG>(*m_helmholtz[comp]);
        for (auto* mg : {m_poisson_mg[comp].get(), m_helmholtz_mg[comp].get()}) {
            setupMLMG(*mg);
        }
    }

    if (m_combined) {
        for (auto* op : {&m_poisson_all, &m_helmholtz_all}) {
            *op = std::make_unique<MultiCoefABecLaplacian>(m_geom, m_grids, m_dmap, *m_info, 3);
            (*op)->setDomainBC(all_bc_lo, all_bc_hi);
            (*op)->setLevelBC(0, nullptr);
            (*op)->setBCoeffs(0, RT(1.0));
        }
        m_poisson_all_mg = std::make_unique<MLMG>(*m_poisson_all);
        m_helmholtz_all_mg = std::make_unique<MLMG>(*m_helmholtz_all);
        setupMLMG(*m_poisson_all_mg);
        setupMLMG(*m_helmholtz_all_mg);
    }

    for (auto& chi_cc : m_chi_cc) {
        chi_cc.define(m_grids, m_dmap, 1, 0);
    }
    if (m_has_eb) {
        for (int comp = 0; comp < 3; ++comp) {
            // one guard layer, to read the mask on both sides of a face
            m_eb_penalty_cc[comp].define(m_grids, m_dmap, 1, 1);
            m_eb_poisson_acoef_cc[comp].define(m_grids, m_dmap, 1, 0);
            for (int idim = 0; idim < AMREX_SPACEDIM; ++idim) {
                m_eb_bcoef[comp][idim].define(
                    amrex::convert(m_grids, IntVect::TheDimensionVector(idim)), m_dmap, 1, 0);
            }
        }
    }
    const int ncomp = m_combined ? 3 : 1;
    m_rhs_cc.define(m_grids, m_dmap, ncomp, 0);
    m_mid_cc.define(m_grids, m_dmap, ncomp, 0);
    m_sol_cc.define(m_grids, m_dmap, ncomp, 1);

    m_is_defined = true;
}

template <class T, class Ops>
void DarwinMLMGPC<T,Ops>::Update ()
{
    BL_PROFILE("DarwinMLMGPC::Update()");

    WARPX_ALWAYS_ASSERT_WITH_MESSAGE(
        IsDefined(),
        "DarwinMLMGPC::Update() called on undefined object" );

    m_ops->ComputeScaledMassMatrixCC(m_chi_cc[0], m_chi_cc[1], m_chi_cc[2]);
    if (m_chi_pairing == 3) {
        UpdateDirectionalCoefficients();
        return;
    }
    // The diagonal block of curl(chi curl(Z)) for component c only holds the
    // chi of the OTHER two directions, e.g. -d_x(chi_yy d_x) - d_y(chi_xx d_y)
    // for Z_z. With a strongly magnetized plasma chi_parallel >> chi_perp, so
    // using chi_cc itself is wrong by that ratio.
    // 0: chi_cc (original), 1: arithmetic, 2: geometric mean of the other two,
    // 3: directional, see UpdateDirectionalCoefficients
    if (m_chi_pairing > 0) {
        const int mode = m_chi_pairing;
#ifdef AMREX_USE_OMP
#pragma omp parallel if (amrex::Gpu::notInLaunchRegion())
#endif
        for (amrex::MFIter mfi(m_chi_cc[0], amrex::TilingIfNotGPU()); mfi.isValid(); ++mfi)
        {
            const amrex::Box& tbx = mfi.tilebox();
            amrex::Array4<amrex::Real> const& cx = m_chi_cc[0].array(mfi);
            amrex::Array4<amrex::Real> const& cy = m_chi_cc[1].array(mfi);
            amrex::Array4<amrex::Real> const& cz = m_chi_cc[2].array(mfi);
            amrex::ParallelFor(tbx, [=] AMREX_GPU_DEVICE (int i, int j, int k)
            {
                const amrex::Real x = amrex::max(cx(i,j,k), amrex::Real(0.0));
                const amrex::Real y = amrex::max(cy(i,j,k), amrex::Real(0.0));
                const amrex::Real z = amrex::max(cz(i,j,k), amrex::Real(0.0));
                if (mode == 1) {
                    cx(i,j,k) = amrex::Real(0.5)*(y + z);
                    cy(i,j,k) = amrex::Real(0.5)*(x + z);
                    cz(i,j,k) = amrex::Real(0.5)*(x + y);
                } else {
                    cx(i,j,k) = std::sqrt(y*z);
                    cy(i,j,k) = std::sqrt(x*z);
                    cz(i,j,k) = std::sqrt(x*y);
                }
            });
        }
    }
    if (m_has_eb) {
        // The EB update flags are filled after Define() is called, so the
        // coefficients are computed at the first update.
        if (!m_eb_coefs_set) {
            ComputeEBCoefficients();
            for (int comp = 0; comp < 3; ++comp) {
                setCoeffs(m_poisson[comp].get(), m_poisson_all.get(), comp, m_eb_poisson_acoef_cc[comp]);
                const amrex::Array<amrex::MultiFab const*, AMREX_SPACEDIM> bcoef =
                    amrex::GetArrOfConstPtrs(m_eb_bcoef[comp]);
                setCoeffs(m_poisson[comp].get(), m_poisson_all.get(), comp, bcoef);
                setCoeffs(m_helmholtz[comp].get(), m_helmholtz_all.get(), comp, bcoef);
            }
            m_eb_coefs_set = true;
        }
        for (int comp = 0; comp < 3; ++comp) {
            amrex::MultiFab::Add(m_chi_cc[comp], m_eb_penalty_cc[comp], 0, 0, 1, 0);
        }
    }
    for (int comp = 0; comp < 3; ++comp) {
        setCoeffs(m_helmholtz[comp].get(), m_helmholtz_all.get(), comp, m_chi_cc[comp]);
    }

    if (m_verbose) {
        const auto* names = "xyz";
        amrex::Print() << "Updating "
                       << amrex::getEnumNameString(PreconditionerType::pc_darwin_mlmg) << ":\n";
        for (int comp = 0; comp < 3; ++comp) {
            const amrex::Real chi_mean = m_chi_cc[comp].sum(0, false)
                / static_cast<amrex::Real>(m_chi_cc[comp].boxArray().numPts());
            amrex::Print() << "    mean chi_" << names[comp] << names[comp]
                           << " = " << chi_mean << "\n";
        }
    }
}

template <class T, class Ops>
void DarwinMLMGPC<T,Ops>::Apply (T& a_x, const T& a_b)
{
    BL_PROFILE("DarwinMLMGPC::Apply()");
    using namespace amrex;

    WARPX_ALWAYS_ASSERT_WITH_MESSAGE(
        IsDefined(),
        "DarwinMLMGPC::Apply() called on undefined object" );
    WARPX_ALWAYS_ASSERT_WITH_MESSAGE(
        a_x.getArrayVecType()==warpx::fields::FieldType::Bfield_fp,
        "DarwinMLMGPC::Apply() - a_x must be a B-staggered solver vector");
    WARPX_ALWAYS_ASSERT_WITH_MESSAGE(
        a_b.getArrayVecType()==warpx::fields::FieldType::Bfield_fp,
        "DarwinMLMGPC::Apply() - a_b must be a B-staggered solver vector");

    const auto& b_mfarrvec = a_b.getArrayVec();
    const auto& x_mfarrvec = a_x.getArrayVec();
    const int lev = 0;

    // One solve per component, or one for all of them
    const int nsolve = m_combined ? 1 : 3;
    const int ncomp = m_combined ? 3 : 1;
    for (int isolve = 0; isolve < nsolve; ++isolve) {

        // Collocate the B-staggered RHS component onto the cell-centered
        // grid by index identification (node i -> cell i; identity for a
        // fully cell-centered component). The dropped top plane in the nodal
        // dimension is the duplicate periodic image, so no information is
        // lost.
        for (int n = 0; n < ncomp; ++n) {
#ifdef AMREX_USE_OMP
#pragma omp parallel if (amrex::Gpu::notInLaunchRegion())
#endif
            for (MFIter mfi(m_rhs_cc, TilingIfNotGPU()); mfi.isValid(); ++mfi)
            {
                const Box& tbx = mfi.tilebox();
                Array4<Real> const& rc = m_rhs_cc.array(mfi, n);
                Array4<const Real> const& bs = b_mfarrvec[lev][isolve+n]->const_array(mfi);
                ParallelFor(tbx, [=] AMREX_GPU_DEVICE (int i, int j, int k)
                {
                    rc(i,j,k) = bs(i,j,k);
                });
            }
        }

        // The two factored solves: Poisson then Helmholtz. Fixed V-cycle
        // count (setFixedIter in setupMLMG) keeps this a fixed linear operator.
        MLMG& poisson_mg = m_combined ? *m_poisson_all_mg : *m_poisson_mg[isolve];
        MLMG& helmholtz_mg = m_combined ? *m_helmholtz_all_mg : *m_helmholtz_mg[isolve];
        m_mid_cc.setVal(0.0);
        poisson_mg.solve({&m_mid_cc}, {&m_rhs_cc}, m_rtol, m_atol);
        m_sol_cc.setVal(0.0);
        helmholtz_mg.solve({&m_sol_cc}, {&m_mid_cc}, m_rtol, m_atol);

        // Map back to the B-staggering (cell i -> node i). Only the top node
        // plane in the nodal dimension reads a guard cell: the periodic
        // image filled by FillBoundary here. In a non-periodic dimension, that
        // plane lies on a PEC wall and is zeroed by the projection below.
        m_sol_cc.FillBoundary(m_geom.periodicity());

        for (int n = 0; n < ncomp; ++n) {
#ifdef AMREX_USE_OMP
#pragma omp parallel if (amrex::Gpu::notInLaunchRegion())
#endif
            for (MFIter mfi(*x_mfarrvec[lev][isolve+n], TilingIfNotGPU()); mfi.isValid(); ++mfi)
            {
                const Box& tbx = mfi.tilebox();
                Array4<Real> const& xs = x_mfarrvec[lev][isolve+n]->array(mfi);
                Array4<const Real> const& sc = m_sol_cc.const_array(mfi, n);
                ParallelFor(tbx, [=] AMREX_GPU_DEVICE (int i, int j, int k)
                {
                    xs(i,j,k) = sc(i,j,k);
                });
            }
        }
    }

    // Project the result at conducting (PEC) walls (zero the wall-normal
    // components on the wall), consistent with the projected operator, and
    // zero it on the faces masked by an embedded boundary.
    m_ops->ApplyPECtoZ(x_mfarrvec[lev], lev, amrex::IntVect(0));
    m_ops->ApplyEBtoZ(x_mfarrvec[lev], lev);
}

template <class T, class Ops>
void DarwinMLMGPC<T,Ops>::ComputeEBCoefficients ()
{
    BL_PROFILE("DarwinMLMGPC::ComputeEBCoefficients()");
    using namespace amrex;

    const auto dxi = m_geom.InvCellSizeArray();
    RT inv_dx2_sum = RT(0.0);
    for (int idim = 0; idim < AMREX_SPACEDIM; ++idim) {
        inv_dx2_sum += dxi[idim]*dxi[idim];
    }
    const RT penalty = m_eb_penalty * inv_dx2_sum;
    const RT reg = m_eb_poisson_reg * inv_dx2_sum;

    // 1 on the masked faces, 0 elsewhere (valid cells), then the periodic
    // images in the guard layer
    m_ops->ComputeEBMaskCC(m_eb_penalty_cc[0], m_eb_penalty_cc[1], m_eb_penalty_cc[2]);

    for (int comp = 0; comp < 3; ++comp) {
        m_eb_penalty_cc[comp].FillBoundary(m_geom.periodicity());

        // bcoef on the cell faces: 1, except on the faces of the staircase
        // wall (between a masked and an unmasked cell) for the components
        // tangential to them (Neumann). The component normal to the face is
        // the one nodal in its direction, idim == comp (Dirichlet).
        for (int idim = 0; idim < AMREX_SPACEDIM; ++idim) {
            const Real wall_bcoef = (idim == comp) ? 1.0_rt : 0.0_rt;
#ifdef AMREX_USE_OMP
#pragma omp parallel if (amrex::Gpu::notInLaunchRegion())
#endif
            for (MFIter mfi(m_eb_bcoef[comp][idim], TilingIfNotGPU()); mfi.isValid(); ++mfi)
            {
                const Box& tbx = mfi.tilebox();
                Array4<Real> const& bc = m_eb_bcoef[comp][idim].array(mfi);
                Array4<const Real> const& mask = m_eb_penalty_cc[comp].const_array(mfi);
                const IntVect sh = IntVect::TheDimensionVector(idim);
                ParallelFor(tbx, [=] AMREX_GPU_DEVICE (int i, int j, int k)
                {
                    const Real m_lo = mask(i-sh[0], j-sh[1], k-sh[2]);
                    const Real m_hi = mask(i, j, k);
                    bc(i,j,k) = (m_lo != m_hi) ? wall_bcoef : 1.0_rt;
                });
            }
        }

        // Poisson acoef: penalty on the masked cells, small regularization
        // elsewhere
#ifdef AMREX_USE_OMP
#pragma omp parallel if (amrex::Gpu::notInLaunchRegion())
#endif
        for (MFIter mfi(m_eb_poisson_acoef_cc[comp], TilingIfNotGPU()); mfi.isValid(); ++mfi)
        {
            const Box& tbx = mfi.tilebox();
            Array4<Real> const& ac = m_eb_poisson_acoef_cc[comp].array(mfi);
            Array4<const Real> const& mask = m_eb_penalty_cc[comp].const_array(mfi);
            ParallelFor(tbx, [=] AMREX_GPU_DEVICE (int i, int j, int k)
            {
                ac(i,j,k) = (mask(i,j,k) > 0.5_rt) ? penalty : reg;
            });
        }
        // the mask becomes the penalty added to the Helmholtz acoef
        m_eb_penalty_cc[comp].mult(penalty, 0, 1, 0);
    }
}

template <class T, class Ops>
void DarwinMLMGPC<T,Ops>::UpdateDirectionalCoefficients ()
{
    // Component c of curl(chi curl(Z)) has the diagonal block
    //     -d_a(chi_ee d_a) - d_e(chi_aa d_e),   (c, a, e) cyclic,
    // i.e. its response to a gradient of Z_c depends on the gradient's direction:
    // in a strongly magnetized plasma by chi_parallel / chi_perp >> 1. With D_c
    // the diagonal tensor of these coefficients (and the larger of the two along
    // c itself, where div(Z) = 0 leaves the choice open), the operator
    //     nabla^4 - div(D_c grad)
    // is approximated by the product of two second-order operators
    //     (-nabla^2 + tau) (-div((1 + D_c/tau) grad))
    // with a uniform tau. The product exceeds the original by the terms
    // tau k^2 + k^2 (k.D_c.k)/tau, so tau is taken comparable to the largest k^2 on
    // the grid, 4 sum(1/dx^2). A uniform tau commutes with the curls; it also
    // makes the first solve diagonally dominant.
    BL_PROFILE("DarwinMLMGPC::UpdateDirectionalCoefficients()");
    using namespace amrex;

    const auto dxi = m_geom.InvCellSizeArray();
    RT inv_dx2_sum = RT(0.0);
    for (int idim = 0; idim < AMREX_SPACEDIM; ++idim) { inv_dx2_sum += dxi[idim]*dxi[idim]; }
    const RT tau = m_tau_factor * RT(4.0) * inv_dx2_sum;
    const RT reg = m_eb_poisson_reg * inv_dx2_sum;

    if (m_has_eb && !m_eb_coefs_set) {
        ComputeEBCoefficients();
        m_eb_coefs_set = true;
    }

    // chi with one guard layer, to average it to the cell faces
    Array<MultiFab, 3> chi;
    for (int d = 0; d < 3; ++d) {
        chi[d].define(m_grids, m_dmap, 1, 1);
        chi[d].setVal(0.0);
        MultiFab::Copy(chi[d], m_chi_cc[d], 0, 0, 1, 0);
        chi[d].FillBoundary(m_geom.periodicity());
    }

    // grid direction idim -> vector component
#if defined(WARPX_DIM_3D)
    const Array<int, AMREX_SPACEDIM> dir = {0, 1, 2};
#elif defined(WARPX_DIM_XZ)
    const Array<int, AMREX_SPACEDIM> dir = {0, 2};
#else
    const Array<int, AMREX_SPACEDIM> dir = {AMREX_D_DECL(2, 2, 2)};
#endif

    for (int comp = 0; comp < 3; ++comp) {
        const int a = (comp + 1) % 3;
        const int e = (comp + 2) % 3;
        Array<MultiFab, AMREX_SPACEDIM> bcoef;
        for (int idim = 0; idim < AMREX_SPACEDIM; ++idim) {
            const IntVect sh = IntVect::TheDimensionVector(idim);
            bcoef[idim].define(amrex::convert(m_grids, sh), m_dmap, 1, 0);
            if (m_has_eb) {
                MultiFab::Copy(bcoef[idim], m_eb_bcoef[comp][idim], 0, 0, 1, 0);
            } else {
                bcoef[idim].setVal(1.0);
            }
            // the chi seen by a gradient along idim: the third direction's, or
            // the larger of the other two for the gradient along comp itself
            const int m1 = (dir[idim] == a) ? e : a;
            const int m2 = (dir[idim] == e) ? a : e;
            const int lo = m_geom.Domain().smallEnd(idim);
            const int hi = m_geom.Domain().bigEnd(idim);
            const bool periodic = m_geom.isPeriodic(idim);
#ifdef AMREX_USE_OMP
#pragma omp parallel if (amrex::Gpu::notInLaunchRegion())
#endif
            for (MFIter mfi(bcoef[idim], TilingIfNotGPU()); mfi.isValid(); ++mfi)
            {
                const Box& tbx = mfi.tilebox();
                Array4<Real> const& bc = bcoef[idim].array(mfi);
                Array4<const Real> const& c1 = chi[m1].const_array(mfi);
                Array4<const Real> const& c2 = chi[m2].const_array(mfi);
                ParallelFor(tbx, [=] AMREX_GPU_DEVICE (int i, int j, int k)
                {
                    // the cells on both sides of the face; at a domain wall, the inner one twice
                    IntVect up(AMREX_D_DECL(i,j,k));
                    IntVect dn = up - sh;
                    if (!periodic) {
                        up[idim] = amrex::min(up[idim], hi);
                        dn[idim] = amrex::max(dn[idim], lo);
                    }
                    const Real d_up = amrex::max(c1(up), c2(up), Real(0.0));
                    const Real d_dn = amrex::max(c1(dn), c2(dn), Real(0.0));
                    bc(i,j,k) *= Real(1.0) + Real(0.5)*(d_up + d_dn)/tau;
                });
            }
        }
        setCoeffs(m_helmholtz[comp].get(), m_helmholtz_all.get(), comp, amrex::GetArrOfConstPtrs(bcoef));

        // First solve: tau, plus the penalty on the masked faces. Second solve: no plasma
        // response in acoef, only the penalty and the regularization of its
        // null space (all of its boundaries can be Neumann or periodic).
        MultiFab acoef(m_grids, m_dmap, 1, 0);
        acoef.setVal(tau);
        if (m_has_eb) {
            MultiFab::Add(acoef, m_eb_penalty_cc[comp], 0, 0, 1, 0);
            setCoeffs(m_poisson[comp].get(), m_poisson_all.get(), comp,
                      amrex::GetArrOfConstPtrs(m_eb_bcoef[comp]));
        }
        setCoeffs(m_poisson[comp].get(), m_poisson_all.get(), comp, acoef);
        acoef.setVal(reg);
        if (m_has_eb) { MultiFab::Add(acoef, m_eb_penalty_cc[comp], 0, 0, 1, 0); }
        setCoeffs(m_helmholtz[comp].get(), m_helmholtz_all.get(), comp, acoef);
    }
}

#endif
