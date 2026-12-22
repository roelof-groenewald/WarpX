/* Copyright 2024 Justin Angus
 *
 * This file is part of WarpX.
 *
 * License: BSD-3-Clause-LBNL
 */
#include "FieldSolver/ImplicitSolvers/WarpXSolverVec.H"
#include "WarpX.H"

#include <AMReX_MFIter.H>
#include <AMReX_ParallelReduce.H>
#include <AMReX_Reduce.H>

#include <algorithm>
#include <memory>

using warpx::fields::FieldType;
std::unique_ptr<WarpXSolverDOF> WarpXSolverVec::m_dofs = nullptr;

WarpXSolverVec::~WarpXSolverVec ()
{
    for (auto & lvl : m_array_vec)
    {
        for (int i =0; i<3; ++i)
        {
            delete lvl[i];
        }
    }
}

void WarpXSolverVec::Define ( WarpX*  a_WarpX,
                         const std::string&  a_vector_type_name,
                         const std::string&  a_scalar_type_name )
{
    WARPX_ALWAYS_ASSERT_WITH_MESSAGE(
        !IsDefined(),
        "WarpXSolverVec::Define() called on already defined WarpXSolverVec");

    WARPX_ALWAYS_ASSERT_WITH_MESSAGE(
        a_WarpX != nullptr,
        "WarpXSolverVec::Define() called with a nullptr WarpX instance");

    m_WarpX = a_WarpX;

    m_num_amr_levels = 1;

    m_vector_type_name = a_vector_type_name;
    m_scalar_type_name = a_scalar_type_name;

    if (m_vector_type_name=="Efield_fp") {
        m_array_type = FieldType::Efield_fp;
    }
    else if (m_vector_type_name=="Bfield_fp") {
        m_array_type = FieldType::Bfield_fp;
    }
    else if (m_vector_type_name=="vector_potential_fp_nodal") {
        m_array_type = FieldType::vector_potential_fp_nodal;
    }
    else if (m_vector_type_name!="none") {
        WARPX_ABORT_WITH_MESSAGE(a_vector_type_name+" "
                    +"is not a valid option for array type used in Definining "
                    +"a WarpXSolverVec. Valid array types are: Efield_fp, Bfield_fp, "
                    +"and vector_potential_fp_nodal");
    }

    if (m_scalar_type_name=="phi_fp") {
        m_scalar_type = FieldType::phi_fp;
    }
    else if (m_scalar_type_name!="none") {
        WARPX_ABORT_WITH_MESSAGE(a_scalar_type_name+" "
                    +"is not a valid option for scalar type used in Definining "
                    +"a WarpXSolverVec. Valid scalar types are: phi_fp");
    }

    m_array_vec.resize(m_num_amr_levels);
    m_scalar_vec.resize(m_num_amr_levels);

    // Define the 3D vector field data container
    if (m_array_type != FieldType::None) {
        WARPX_ALWAYS_ASSERT_WITH_MESSAGE(
            isFieldArray(m_array_type),
            "WarpXSolverVec::Define() called with array_type not an array field");
        for (int lev = 0; lev < m_num_amr_levels; ++lev) {
            const ablastr::fields::VectorField this_array = m_WarpX->m_fields.get_alldirs(m_vector_type_name, lev);
            for (int n = 0; n < 3; n++) {
                m_array_vec[lev][n] = new amrex::MultiFab( this_array[n]->boxArray(),
                                                           this_array[n]->DistributionMap(),
                                                           this_array[n]->nComp(),
                                                           amrex::IntVect::TheZeroVector() );
            }
        }
    }

    // Define the scalar data container
    if (m_scalar_type != FieldType::None) {
        WARPX_ALWAYS_ASSERT_WITH_MESSAGE(
            !isFieldArray(m_scalar_type),
            "WarpXSolverVec::Define() called with scalar_type not a scalar field ");
        for (int lev = 0; lev < m_num_amr_levels; ++lev) {
            const amrex::MultiFab* this_mf = m_WarpX->m_fields.get(m_scalar_type_name,lev);
            m_scalar_vec[lev] = new amrex::MultiFab( this_mf->boxArray(),
                                                     this_mf->DistributionMap(),
                                                     this_mf->nComp(),
                                                     amrex::IntVect::TheZeroVector() );
        }
    }

    WARPX_ALWAYS_ASSERT_WITH_MESSAGE(
        m_array_type != FieldType::None ||
        m_scalar_type != FieldType::None,
        "WarpXSolverVec cannot be defined with both array and scalar vecs FieldType::None");
    if (m_dofs == nullptr) {
        m_dofs = std::make_unique<WarpXSolverDOF>();
        m_dofs->Define(m_WarpX, m_num_amr_levels, m_vector_type_name, m_scalar_type_name);
        amrex::ExecOnFinalize([p=&m_dofs] () { p->reset(); });
    }

    m_is_defined = true;
}

void WarpXSolverVec::Copy ( warpx::fields::FieldType  a_array_type,
                            warpx::fields::FieldType  a_scalar_type,
                            bool allow_type_mismatch)
{
    WARPX_ALWAYS_ASSERT_WITH_MESSAGE(
        IsDefined(),
        "WarpXSolverVec::Copy() called on undefined WarpXSolverVec");
    WARPX_ALWAYS_ASSERT_WITH_MESSAGE(
        (a_array_type==m_array_type &&
        a_scalar_type==m_scalar_type) || allow_type_mismatch,
        "WarpXSolverVec::Copy() called with vecs of different types");

    for (int lev = 0; lev < m_num_amr_levels; ++lev) {
        if (m_array_type != FieldType::None) {
            const ablastr::fields::VectorField this_array = m_WarpX->m_fields.get_alldirs(a_array_type, lev);
            for (int n = 0; n < 3; ++n) {
                amrex::MultiFab::Copy( *m_array_vec[lev][n], *this_array[n], 0, 0, m_ncomp,
                                       amrex::IntVect::TheZeroVector() );
            }
        }
        if (m_scalar_type != FieldType::None) {
            const amrex::MultiFab* this_mf = m_WarpX->m_fields.get(a_scalar_type,lev);
            amrex::MultiFab::Copy( *m_scalar_vec[lev], *this_mf, 0, 0, m_ncomp,
                                   amrex::IntVect::TheZeroVector() );
        }
    }
}

void WarpXSolverVec::copyFrom ( const amrex::Real* const a_arr)
{
    BL_PROFILE("WarpXSolverVec::copyFrom");
    WARPX_ALWAYS_ASSERT_WITH_MESSAGE(
        IsDefined(),
        "WarpXSolverVec::CopyFrom() called on undefined WarpXSolverVec");
    WARPX_ALWAYS_ASSERT_WITH_MESSAGE(
        (m_dofs != nullptr),
        "WarpXSolverVec::CopyFrom() DOF object is a nullptr");
    for (int lev = 0; lev < m_num_amr_levels; ++lev) {
        if (m_array_type != FieldType::None) {
            for (int n = 0; n < 3; ++n) {
                auto ncomp = m_array_vec[lev][n]->nComp();
                for (amrex::MFIter mfi(*(m_dofs->m_array)[lev][n]); mfi.isValid(); ++mfi) {
                    auto bx = mfi.tilebox();
                    auto data_arr = m_array_vec[lev][n]->array(mfi);
                    auto dof_arr = m_dofs->m_array[lev][n]->const_array(mfi);
                    ParallelFor( bx, [=] AMREX_GPU_DEVICE (int i, int j, int k)
                    {
                        for (int v = 0; v < ncomp; v++) {
                            const  int dof = dof_arr(i,j,k,2*v); // local
                            if (dof >= 0) {
                                data_arr(i,j,k,v) = a_arr[dof];
                            }
                        }
                    });
                }
                m_array_vec[lev][n]->FillBoundaryAndSync(m_WarpX->Geom(lev).periodicity());
            }
        }
        if (m_scalar_type != FieldType::None) {
            auto ncomp = m_scalar_vec[lev]->nComp();
            for (amrex::MFIter mfi(*(m_dofs->m_scalar)[lev]); mfi.isValid(); ++mfi) {
                auto bx = mfi.tilebox();
                auto data_arr = m_scalar_vec[lev]->array(mfi);
                auto dof_arr = m_dofs->m_scalar[lev]->const_array(mfi);
                ParallelFor( bx, [=] AMREX_GPU_DEVICE (int i, int j, int k)
                {
                    for (int v = 0; v < ncomp; v++) {
                        const int dof = dof_arr(i,j,k,2*v); // local
                        if (dof >= 0) {
                            data_arr(i,j,k,v) = a_arr[dof];
                        }
                    }
                });
            }
            m_scalar_vec[lev]->FillBoundaryAndSync(m_WarpX->Geom(lev).periodicity());
        }
    }
}

void WarpXSolverVec::copyTo ( amrex::Real* const a_arr) const
{
    BL_PROFILE("WarpXSolverVec::copyTo");
    WARPX_ALWAYS_ASSERT_WITH_MESSAGE(
        IsDefined(),
        "WarpXSolverVec::CopyTo() called on undefined WarpXSolverVec");
    WARPX_ALWAYS_ASSERT_WITH_MESSAGE(
        (m_dofs != nullptr),
        "WarpXSolverVec::CopyTo() DOF object is a nullptr");
    for (int lev = 0; lev < m_num_amr_levels; ++lev) {
        if (m_array_type != FieldType::None) {
            for (int n = 0; n < 3; ++n) {
                auto ncomp = m_array_vec[lev][n]->nComp();
                for (amrex::MFIter mfi(*(m_dofs->m_array)[lev][n]); mfi.isValid(); ++mfi) {
                    auto bx = mfi.tilebox();
                    auto data_arr = m_array_vec[lev][n]->const_array(mfi);
                    auto dof_arr = m_dofs->m_array[lev][n]->const_array(mfi);
                    ParallelFor( bx, [=] AMREX_GPU_DEVICE (int i, int j, int k)
                    {
                        for (int v = 0; v < ncomp; v++) {
                            const int dof = dof_arr(i,j,k,2*v); // local
                            if (dof >= 0) {
                                a_arr[dof] = data_arr(i,j,k,v);
                            }
                        }
                    });
                }
            }
        }
        if (m_scalar_type != FieldType::None) {
            auto ncomp = m_scalar_vec[lev]->nComp();
            for (amrex::MFIter mfi(*(m_dofs->m_scalar)[lev]); mfi.isValid(); ++mfi) {
                auto bx = mfi.tilebox();
                auto data_arr = m_scalar_vec[lev]->const_array(mfi);
                auto dof_arr = m_dofs->m_scalar[lev]->const_array(mfi);
                ParallelFor( bx, [=] AMREX_GPU_DEVICE (int i, int j, int k)
                {
                    for (int v = 0; v < ncomp; v++) {
                        const int dof = dof_arr(i,j,k,2*v); // local
                        if (dof >= 0) {
                            a_arr[dof] = data_arr(i,j,k,v);
                        }
                    }
                });
            }
        }
    }
}

[[nodiscard]] amrex::Real WarpXSolverVec::dotProduct ( const WarpXSolverVec&  a_X ) const
{
    assertIsDefined( a_X );
    assertSameType( a_X );

    amrex::Real result = 0.0;
    const bool local = true;
    for (int lev = 0; lev < m_num_amr_levels; ++lev) {
        if (m_array_type != FieldType::None) {
            for (int n = 0; n < 3; ++n) {
                const amrex::iMultiFab* dotMask = m_WarpX->getFieldDotMaskPointer(m_array_type, lev, ablastr::fields::Direction{n});
                auto rtmp = amrex::MultiFab::Dot( *dotMask,
                                                  *m_array_vec[lev][n], 0,
                                                  *a_X.getArrayVec()[lev][n], 0, 1, 0, local);
                result += rtmp;
            }
        }
        if (m_scalar_type != FieldType::None) {
            const amrex::iMultiFab* dotMask = m_WarpX->getFieldDotMaskPointer(m_scalar_type,lev, ablastr::fields::Direction{0});
            auto rtmp = amrex::MultiFab::Dot( *dotMask,
                                              *m_scalar_vec[lev], 0,
                                              *a_X.getScalarVec()[lev], 0, 1, 0, local);
            result += rtmp;
        }
    }
    amrex::ParallelAllReduce::Sum(result, amrex::ParallelContext::CommunicatorSub());
    return result;
}

amrex::Vector<amrex::MultiFab*> WarpXSolverVec::allMultiFabs () const
{
    amrex::Vector<amrex::MultiFab*> mfs;
    for (int lev = 0; lev < m_num_amr_levels; ++lev) {
        if (m_array_type != FieldType::None) {
            for (int n = 0; n < 3; ++n) { mfs.push_back(m_array_vec[lev][n]); }
        }
        if (m_scalar_type != FieldType::None) { mfs.push_back(m_scalar_vec[lev]); }
    }
    return mfs;
}

namespace
{
    // Number of vectors that one kernel of dotProducts() and incrementAll() handles
    constexpr int batch_size = 8;

    // Loop without the device synchronization at the end of each MFIter loop,
    // which the callers do once for all of their loops instead
    amrex::MFItInfo noSyncInfo ()
    {
        amrex::MFItInfo info;
        info.DisableDeviceSync();
        if (amrex::TilingIfNotGPU()) { info.EnableTiling(); }
        return info;
    }

    // Data pointers of field a_c of the vectors a_first, ..., a_first+batch_size-1
    // on one box. All vectors have the same layout and no guard cells, so one
    // offset is valid for all of them. Beyond the last vector, that one is repeated.
    amrex::GpuArray<amrex::Real const*, batch_size>
    batchPointers (const amrex::Vector<amrex::Vector<amrex::MultiFab*>>& a_X,
                   int a_first, int a_c, const amrex::MFIter& a_mfi)
    {
        amrex::GpuArray<amrex::Real const*, batch_size> p{};
        const int last = static_cast<int>(a_X.size()) - 1;
        for (int m = 0; m < batch_size; ++m) {
            p[m] = (*a_X[std::min(a_first+m, last)][a_c])[a_mfi].dataPtr();
        }
        return p;
    }
}

amrex::Vector<amrex::Real>
WarpXSolverVec::dotProducts ( const amrex::Vector<WarpXSolverVec>& a_X, const int a_n ) const
{
    BL_PROFILE("WarpXSolverVec::dotProducts()");
    using namespace amrex;

    if (a_n <= 0) { return {}; }

    Vector<Vector<MultiFab*>> X;
    for (int m = 0; m < a_n; ++m) {
        assertIsDefined( a_X[m] );
        assertSameType( a_X[m] );
        X.push_back(a_X[m].allMultiFabs());
    }
    const Vector<MultiFab*> Y = allMultiFabs();
    // points shared by several boxes count once
    Vector<const iMultiFab*> masks;
    for (int lev = 0; lev < m_num_amr_levels; ++lev) {
        if (m_array_type != FieldType::None) {
            for (int n = 0; n < 3; ++n) {
                masks.push_back(m_WarpX->getFieldDotMaskPointer(m_array_type, lev, ablastr::fields::Direction{n}));
            }
        }
        if (m_scalar_type != FieldType::None) {
            masks.push_back(m_WarpX->getFieldDotMaskPointer(m_scalar_type, lev, ablastr::fields::Direction{0}));
        }
    }

    using Ops = ReduceOps<ReduceOpSum, ReduceOpSum, ReduceOpSum, ReduceOpSum,
                          ReduceOpSum, ReduceOpSum, ReduceOpSum, ReduceOpSum>;
    using Data = ReduceData<Real, Real, Real, Real, Real, Real, Real, Real>;
    using Tuple = typename Data::Type;
    static_assert(GpuTupleSize<Tuple>::value == batch_size);
    struct Batch { Ops ops; Data data{ops}; };

    // Launch the kernels of all batches before waiting for the first result
    const MFItInfo info = noSyncInfo();
    Vector<std::unique_ptr<Batch>> batches;
    for (int first = 0; first < a_n; first += batch_size) {
        batches.push_back(std::make_unique<Batch>());
        Batch& batch = *batches.back();
        for (int c = 0; c < static_cast<int>(Y.size()); ++c) {
#ifdef AMREX_USE_OMP
#pragma omp parallel if (Gpu::notInLaunchRegion())
#endif
            for (MFIter mfi(*Y[c], info); mfi.isValid(); ++mfi) {
                Array4<Real const> const& y = Y[c]->const_array(mfi);
                Array4<int const> const& mask = masks[c]->const_array(mfi);
                Real const* const AMREX_RESTRICT py = y.dataPtr();
                auto const p = batchPointers(X, first, c, mfi);
                batch.ops.eval(mfi.tilebox(), batch.data,
                [=] AMREX_GPU_DEVICE (int i, int j, int k) -> Tuple
                {
                    const Long o = y.ptr(i,j,k) - py;
                    const Real w = mask(i,j,k) ? py[o] : Real(0.0);
                    return {w*p[0][o], w*p[1][o], w*p[2][o], w*p[3][o],
                            w*p[4][o], w*p[5][o], w*p[6][o], w*p[7][o]};
                });
            }
        }
    }
    Gpu::streamSynchronizeAll();

    Vector<Real> result;
    for (auto& batch : batches) {
        const Tuple r = batch->data.value(batch->ops);
        const GpuArray<Real, batch_size> v{
            amrex::get<0>(r), amrex::get<1>(r), amrex::get<2>(r), amrex::get<3>(r),
            amrex::get<4>(r), amrex::get<5>(r), amrex::get<6>(r), amrex::get<7>(r)};
        for (int m = 0; m < batch_size && static_cast<int>(result.size()) < a_n; ++m) {
            result.push_back(v[m]);
        }
    }
    ParallelAllReduce::Sum(result.data(), a_n, ParallelContext::CommunicatorSub());
    return result;
}

void WarpXSolverVec::incrementAll ( const amrex::Vector<WarpXSolverVec>& a_X, const int a_n,
                                    const amrex::Vector<amrex::Real>& a_a )
{
    BL_PROFILE("WarpXSolverVec::incrementAll()");
    using namespace amrex;

    if (a_n <= 0) { return; }

    Vector<Vector<MultiFab*>> X;
    for (int m = 0; m < a_n; ++m) {
        assertIsDefined( a_X[m] );
        assertSameType( a_X[m] );
        X.push_back(a_X[m].allMultiFabs());
    }
    const Vector<MultiFab*> Y = allMultiFabs();

    // Successive batches update the same box on the same GPU stream, i.e. in order
    const MFItInfo info = noSyncInfo();
    for (int first = 0; first < a_n; first += batch_size) {
        GpuArray<Real, batch_size> a{}; // zero beyond the last vector
        for (int m = 0; m < batch_size && first+m < a_n; ++m) { a[m] = a_a[first+m]; }
        for (int c = 0; c < static_cast<int>(Y.size()); ++c) {
#ifdef AMREX_USE_OMP
#pragma omp parallel if (Gpu::notInLaunchRegion())
#endif
            for (MFIter mfi(*Y[c], info); mfi.isValid(); ++mfi) {
                Array4<Real> const& y = Y[c]->array(mfi);
                Real* const AMREX_RESTRICT py = y.dataPtr();
                auto const p = batchPointers(X, first, c, mfi);
                ParallelFor(mfi.tilebox(), [=] AMREX_GPU_DEVICE (int i, int j, int k)
                {
                    const Long o = y.ptr(i,j,k) - py;
                    py[o] += a[0]*p[0][o] + a[1]*p[1][o] + a[2]*p[2][o] + a[3]*p[3][o]
                           + a[4]*p[4][o] + a[5]*p[5][o] + a[6]*p[6][o] + a[7]*p[7][o];
                });
            }
        }
    }
    Gpu::streamSynchronizeAll();
}
