# Install product headers using the same ownership gates as root source lists.
# Public counterparts of compiled sources and the shared contracts listed below
# remain available across directory boundaries. No disabled method is restored
# by following a conditional include in an enabled header.
function(atv_install_headers target)
    set(header_root "${CMAKE_SOURCE_DIR}/include/atomiverse")
    set(excluded)
    if(NOT ATV_BUILD_GPU)
        list(APPEND excluded "^cuda/" "^cpu/frame/transfer\\.h$")
    endif()
    if(NOT ATV_BUILD_KOKKOS)
        list(APPEND excluded "^portable/")
    endif()
    if(NOT ATV_BUILD_MD)
        list(
            APPEND excluded
            "^(cpu|cuda)/dynamics/"
            "^cpu/record/pressure_series_recorder\\.h$"
            "^cpu/electrodes/"
            "^cuda/communication/multi_gpu\\.cuh$"
            "^cuda/record/(pressure_series|mrec_recorder)\\.cuh$"
        )
    endif()
    if(NOT ATV_BUILD_MC)
        list(APPEND excluded "^(cpu|cuda)/montecarlo/")
    endif()
    if(NOT ATV_BUILD_MINIMIZER)
        list(APPEND excluded "^(cpu|cuda)/minimize/" "^cpu/task/internal/minimize_builders\\.h$")
    endif()
    if(NOT ATV_BUILD_VIB)
        list(APPEND excluded "^cpu/vibration/")
    endif()
    if(NOT ATV_BUILD_FEM)
        list(APPEND excluded "^cpu/finite_element/")
    endif()
    if(NOT ATV_BUILD_PATH)
        list(APPEND excluded "^core/path/" "^(cpu|cuda)/(path|replica|bias)/")
    endif()
    if(NOT ATV_BUILD_HF AND NOT ATV_BUILD_PW)
        list(APPEND excluded "^electronic/xc_functional\\.h$")
    endif()
    if(NOT ATV_BUILD_HF)
        list(
            APPEND excluded
            "^(cpu|cuda)/scf/"
            "^core/scf/rt_td\\.h$"
            "^cpu/observe/(multipole|lowdin|esp_charges|resp_charges|mulliken|density|hirshfeld)\\.h$"
            "^cpu/observe/internal/hirshfeld\\.h$"
            "^cpu/record/(cube|density_cube_writer|orbital_cube_writer)\\.h$"
            "^cpu/multiscale/(nuclear_site_evaluator|qmmm_electrostatic)\\.h$"
            "^cpu/electronic/cpmd\\.h$"
            "^cuda/observe/(mulliken|lowdin|esp_charges|hirshfeld)\\.cuh$"
        )
    endif()
    if(NOT ATV_BUILD_PW)
        list(
            APPEND excluded
            "^(cpu|cuda)/planewave/"
            "^electronic/norm_conserving_potential\\.h$"
            "^cpu/electronic/(berry_phase|k_points|spectrum|wannier_localization)\\.h$"
        )
    endif()
    if(NOT ATV_BUILD_GPW)
        list(
            APPEND excluded
            "^(cpu|cuda)/gpw/"
            "^cpu/xc/"
            "^cpu/electronic/(car_parrinello|second_gen_cp|xl_bomd_force)\\.h$"
        )
    endif()
    if(NOT ATV_BUILD_CLASS2)
        list(APPEND excluded "^(cpu/|cuda/)?potentials/class2/")
    endif()
    if(NOT ATV_BUILD_KSPACE)
        # Direct Ewald/FMM and common operator contracts are always compiled.
        list(
            APPEND excluded
            "^cpu/longrange/multilevel_summation\\.h$"
            "^cpu/longrange/(pme[^/]*|pppm[^/]*)\\.h$"
            "^cuda/longrange/pme\\.cuh$"
        )
    endif()
    if(NOT ATV_BUILD_POTENTIALS)
        list(
            APPEND excluded
            "^(cpu/|cuda/)?potentials/"
            "^cpu/longrange/ewald_group_group\\.h$"
            "^cpu/task/internal/potential_builders\\.h$"
        )
    endif()
    if(NOT ATV_BUILD_NEIGHBOR)
        list(APPEND excluded "^(cpu|cuda)/neighbor/")
    endif()
    if(NOT ATV_BUILD_EVALUATE)
        list(APPEND excluded "^(cpu|cuda)/evaluate/")
    endif()
    if(NOT ATV_BUILD_MD OR NOT ATV_BUILD_EVALUATE)
        list(APPEND excluded "^cpu/path/internal/hremd_soft\\.h$")
    endif()
    if(NOT ATV_BUILD_SEMIEMPIRICAL)
        list(
            APPEND excluded
            "^(cpu/|cuda/|core/)?semiempirical/"
            "^cpu/multiscale/qmmm_(mechanical|oniom)\\.h$"
        )
    endif()
    if(NOT ATV_BUILD_SEMIEMPIRICAL OR NOT ATV_BUILD_HF)
        list(APPEND excluded "^cpu/multiscale/qmmm_polarizable\\.h$")
    endif()
    if(NOT ATV_BUILD_FEM OR NOT ATV_BUILD_MD)
        list(
            APPEND excluded
            "^cpu/multiscale/(continuum_contact|continuum_tie|elastic_solid|molpy_exchange|static_continuum_tie)\\.h$"
            "^cpu/multiscale/internal/(defect_mesh|defect_overlay|defect_radius|defect_transfer|whitney_lift|whitney_patch)\\.h$"
            "^cpu/multiscale/internal/(group_projection|j2_brick|j2_increment|j2_origin|midpoint_correction|modal_projection|overlap_weights|remap_energy|site_fit|slab_elasticity)\\.h$"
            "^cpu/multiscale/internal/(moving_crossings|moving_moments|moving_transfer|nodal_force|prescribed_path)\\.h$"
            "^cpu/multiscale/internal/(bath_verlet|bond_path|brick_embedding|clamped_balance|eam_difference|eam_work|embedded_eam|embedded_fields|embedded_step|site_pairs|weighted_eam)\\.h$"
            "^cpu/multiscale/internal/(projected_slab|projected_ties|sliding_transfer|traction_filter|traction_mesh|traction_ties)\\.h$"
            "^cpu/multiscale/internal/(thermal_(assembly|contact|diffusion|mode|patch|star|step|surface|window))\\.h$"
        )
    endif()
    if(NOT ATV_BUILD_ANALYSIS)
        list(
            APPEND excluded
            "^cpu/observe/(rdf|rdf_curve|msd|vacf|trajectory_metrics)\\.h$"
            "^cuda/observe/rdf\\.cuh$"
        )
    endif()
    if(NOT ATV_BUILD_IO)
        # LAMMPS data/coefficient readers are in the always-on source set.
        list(
            APPEND excluded
            "^cpu/io/(frame_writer|extxyz)\\.h$"
            "^cpu/record/(xyz|xyz_recorder|mrec|mrec_recorder)\\.h$"
            "^cuda/record/mrec_recorder\\.cuh$"
            "^cpu/minimize/(trajectory_writer|final_geometry)\\.h$"
        )
    endif()
    if(NOT ATV_BUILD_MOLPY)
        list(
            APPEND excluded
            "^(cpu|cuda)/(frame|finite_element|multiscale)/molpy_exchange\\.(h|cuh)$"
            "^cpu/task/"
            "^cpu/multiscale/internal/classical_nonbonded\\.h$"
            "^cpu/multiscale/internal/(eam_difference|eam_work|embedded_eam|embedded_fields|embedded_step|weighted_eam)\\.h$"
            "^cpu/potentials/(eam|eam_potential|sw)\\.h$"
            "^molpy\\.hpp$"
        )
    endif()

    # These are data/protocol contracts, not method implementations. The core
    # Driver template names CUDA-free contracts even in CPU-only builds;
    # OutcomePolicy uses MC's transaction record independently of the MC driver.
    set(shared
        "^cuda/(component/(component|context)\\.cuh|driver/driver_node\\.h|frame/(frame|box|types)\\.cuh)$"
        "^cpu/montecarlo/transaction\\.h$"
        "^cpu/neighbor/pair_list\\.h$"
        "^cpu/potentials/force_scratch\\.h$"
        "^cpu/potentials/lj_type_coeff\\.h$"
    )
    if(ATV_BUILD_PW)
        list(APPEND shared "^cpu/xc/xc_functional\\.h$")
    endif()

    file(
        GLOB_RECURSE headers
        CONFIGURE_DEPENDS
        RELATIVE "${header_root}"
        "${header_root}/*.h"
        "${header_root}/*.cuh"
        "${header_root}/*.hpp"
        "${header_root}/cpu/semiempirical/*.inc"
        "${header_root}/cuda/semiempirical/gfn1/*.inc"
    )
    set(selected)
    foreach(header IN LISTS headers)
        set(omit FALSE)
        foreach(pattern IN LISTS excluded)
            if(header MATCHES "${pattern}")
                set(omit TRUE)
                break()
            endif()
        endforeach()
        foreach(pattern IN LISTS shared)
            if(header MATCHES "${pattern}")
                set(omit FALSE)
                break()
            endif()
        endforeach()
        if(NOT omit)
            list(APPEND selected "${header_root}/${header}")
        endif()
    endforeach()

    # Retain public counterparts of compiled sources.
    # This follows actual ownership, including shared implementations that live
    # under another method directory; no extra product is enabled by installation.
    get_target_property(sources ${target} SOURCES)
    foreach(source IN LISTS sources)
        if(NOT IS_ABSOLUTE "${source}")
            set(source "${CMAKE_SOURCE_DIR}/${source}")
        endif()
        file(RELATIVE_PATH source "${CMAKE_SOURCE_DIR}/src" "${source}")
        string(REGEX REPLACE "\\.[^.]+$" "" stem "${source}")
        foreach(extension h cuh hpp)
            if(EXISTS "${header_root}/${stem}.${extension}")
                list(APPEND selected "${header_root}/${stem}.${extension}")
            endif()
        endforeach()
    endforeach()
    list(REMOVE_DUPLICATES selected)
    list(SORT selected)
    foreach(header IN LISTS selected)
        file(RELATIVE_PATH relative "${header_root}" "${header}")
        get_filename_component(directory "${relative}" DIRECTORY)
        install(FILES "${header}" DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}/atomiverse/${directory}")
    endforeach()
endfunction()
