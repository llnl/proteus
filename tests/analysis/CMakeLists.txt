foreach(test IN ITEMS contextual_use_def lambda_memory_safety)
    add_executable(${test} ${test}.cpp
        ${PROJECT_SOURCE_DIR}/src/runtime/Error.cpp)
    target_include_directories(${test} PRIVATE
        ${PROJECT_SOURCE_DIR}/src/pass
        ${PROJECT_SOURCE_DIR}/include
        ${PROJECT_SOURCE_DIR}/src/include)
    target_include_directories(${test} SYSTEM PRIVATE ${LLVM_INCLUDE_DIRS})
    target_compile_definitions(${test} PRIVATE
        ${PROTEUS_LLVM_PASSPLUGIN_DEFINITIONS})
    if(LLVM_LINK_LLVM_DYLIB)
        target_link_libraries(${test} PRIVATE LLVM)
    else()
        llvm_map_components_to_libnames(contextual_use_def_libs
            Analysis AsmParser Core Support TransformUtils)
        target_link_libraries(${test} PRIVATE ${contextual_use_def_libs})
    endif()
    if(NOT LLVM_ENABLE_RTTI)
        target_compile_options(${test} PRIVATE -fno-rtti)
    endif()
    add_test(NAME ${test} COMMAND ${test}
        ${CMAKE_CURRENT_SOURCE_DIR}/${test}.ll)
endforeach()
set_tests_properties(lambda_memory_safety PROPERTIES TIMEOUT 10)

foreach(case pointer_slot nested_holder pointer_array returned_pointer)
    add_test(NAME contextual_use_def.${case} COMMAND contextual_use_def
        ${CMAKE_CURRENT_SOURCE_DIR}/contextual_reachable_storage.ll ${case})
endforeach()

add_test(NAME contextual_use_def.floating_alias COMMAND contextual_use_def
    ${CMAKE_CURRENT_SOURCE_DIR}/contextual_use_def.ll floating_alias)
