function(monel_add_cxxbridge target_name)
    set(options)
    set(one_value_keywords CRATE FILE TARGET_OS REGEN_TARGET)
    cmake_parse_arguments(PARSE_ARGV 1 argument "${options}" "${one_value_keywords}" "")

    foreach(required_keyword CRATE FILE TARGET_OS)
        if(NOT argument_${required_keyword})
            message(FATAL_ERROR "monel_add_cxxbridge requires ${required_keyword}")
        endif()
    endforeach()

    get_target_property(manifest_path "${argument_CRATE}" INTERFACE_COR_PACKAGE_MANIFEST_PATH)
    if(NOT EXISTS "${manifest_path}")
        message(FATAL_ERROR "Monel could not locate the Cargo manifest for ${argument_CRATE}")
    endif()
    get_filename_component(manifest_directory "${manifest_path}" DIRECTORY)

    _corrosion_check_cxx_version("${manifest_directory}" cxxbridge_version)
    if(NOT cxxbridge_version)
        execute_process(
            COMMAND
                "${CMAKE_COMMAND}" -E env
                "CARGO_BUILD_RUSTC=${RUSTC_EXECUTABLE}"
                "${CARGO_EXECUTABLE}" tree -i cxx --all-features --target all --depth=0
            WORKING_DIRECTORY "${manifest_directory}"
            RESULT_VARIABLE monel_cxx_probe_result
            OUTPUT_VARIABLE monel_cxx_probe_stdout
            ERROR_VARIABLE monel_cxx_probe_stderr
        )
        message(
            FATAL_ERROR
            "Monel requires an exact cxxbridge version for ${argument_CRATE}.\n"
            "  Rust_TOOLCHAIN: ${Rust_TOOLCHAIN} (rustc ${Rust_VERSION})\n"
            "  CARGO_EXECUTABLE: ${CARGO_EXECUTABLE}\n"
            "  cargo tree exit code: ${monel_cxx_probe_result}\n"
            "  cargo tree stdout: ${monel_cxx_probe_stdout}\n"
            "  cargo tree stderr: ${monel_cxx_probe_stderr}"
        )
    endif()

    set(cxxbridge_root "${CMAKE_BINARY_DIR}/corrosion/cxxbridge_v${cxxbridge_version}")
    set(cxxbridge "${cxxbridge_root}/bin/cxxbridge")
    if(Rust_CARGO_HOST_OS STREQUAL "windows")
        string(APPEND cxxbridge ".exe")
    endif()

    set(cxxbridge_tool_target "monel-cxxbridge-v${cxxbridge_version}")
    if(NOT TARGET "${cxxbridge_tool_target}")
        add_custom_command(
            OUTPUT "${cxxbridge}"
            COMMAND "${CMAKE_COMMAND}" -E make_directory "${cxxbridge_root}"
            COMMAND
                "${CMAKE_COMMAND}" -E env
                "CARGO_BUILD_RUSTC=$CACHE{CORROSION_TOOLS_RUSTC}"
                "$CACHE{CORROSION_TOOLS_CARGO}" install
                cxxbridge-cmd
                --version "${cxxbridge_version}"
                --locked
                --root "${cxxbridge_root}"
                --quiet
            COMMENT "Building target-aware cxxbridge ${cxxbridge_version}"
        )
        add_custom_target("${cxxbridge_tool_target}" DEPENDS "${cxxbridge}")
    endif()

    if(TARGET "cargo-build_${argument_CRATE}")
        add_dependencies("cargo-build_${argument_CRATE}" "${cxxbridge_tool_target}")
    endif()

    get_filename_component(source_name "${argument_FILE}" NAME_WE)
    set(rust_source "${manifest_directory}/src/${argument_FILE}")
    set(generated_root "${CMAKE_CURRENT_BINARY_DIR}/corrosion_generated/cxxbridge/${target_name}")
    set(include_root "${generated_root}/include")
    set(header "${include_root}/${target_name}/${source_name}.h")
    set(source "${generated_root}/src/${source_name}.cpp")
    set(cxx_header "${include_root}/rust/cxx.h")
    file(MAKE_DIRECTORY "${include_root}/${target_name}" "${include_root}/rust" "${generated_root}/src")

    add_custom_command(
        OUTPUT "${cxx_header}"
        COMMAND "${cxxbridge}" --header --output "${cxx_header}"
        DEPENDS "${cxxbridge_tool_target}"
        COMMENT "Generating rust/cxx.h for ${target_name}"
    )
    add_custom_command(
        OUTPUT "${header}" "${source}"
        COMMAND
            "${cxxbridge}" "${rust_source}"
            --cfg "target_os=\\\"${argument_TARGET_OS}\\\""
            --header
            --output "${header}"
        COMMAND
            "${cxxbridge}" "${rust_source}"
            --cfg "target_os=\\\"${argument_TARGET_OS}\\\""
            --output "${source}"
            --include "${target_name}/${source_name}.h"
        DEPENDS "${cxxbridge_tool_target}" "${rust_source}"
        COMMENT "Generating target-aware CXX bindings for ${argument_CRATE}"
    )

    add_library("${target_name}" STATIC "${source}" "${header}" "${cxx_header}")
    target_include_directories("${target_name}" PUBLIC "${include_root}")
    target_compile_features("${target_name}" PUBLIC cxx_std_11)
    if(TARGET "${argument_CRATE}-static")
        target_link_libraries("${target_name}" PRIVATE "${argument_CRATE}-static")
        target_link_libraries("${argument_CRATE}-static" INTERFACE "${target_name}")
    endif()

    if(argument_REGEN_TARGET)
        add_custom_target("${argument_REGEN_TARGET}" DEPENDS "${header}" "${cxx_header}")
    endif()
endfunction()
