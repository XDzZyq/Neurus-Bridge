cmake_minimum_required(VERSION 3.24)
project(NeurusBridge VERSION 0.1.0 LANGUAGES CXX)

include(GNUInstallDirs)
include(CMakePackageConfigHelpers)
option(NEURUS_BRIDGE_BUILD_PYTHON "Build the Python extension" OFF)
option(NEURUS_BRIDGE_BUILD_TESTS "Build standalone native tests" ${PROJECT_IS_TOP_LEVEL})

add_library(neurus_bridge_core STATIC
	src/TensorSpec.cpp
	src/TensorBuffer.cpp
	src/NeurusBridge.cpp
)
add_library(NeurusBridge::Core ALIAS neurus_bridge_core)
set_target_properties(neurus_bridge_core PROPERTIES
	EXPORT_NAME Core
	POSITION_INDEPENDENT_CODE ON
)
target_compile_features(neurus_bridge_core PUBLIC cxx_std_20)
target_include_directories(neurus_bridge_core
	PUBLIC
		$<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
		$<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/third_party/dlpack/include>
		$<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>
	PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src
)
add_subdirectory(src/platform)

if(NEURUS_BRIDGE_BUILD_PYTHON)
	set(PYBIND11_FINDPYTHON ON)
	find_package(Python REQUIRED COMPONENTS Interpreter Development.Module)
	find_package(pybind11 3 CONFIG REQUIRED)
	pybind11_add_module(_native bindings/python/Module.cpp)
	target_link_libraries(_native PRIVATE NeurusBridge::Core)
	target_include_directories(_native PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
	# CUDA is an optional import backend. The standalone core and non-Windows
	# wheels remain independent of both CUDA and Vulkan.
	if(WIN32)
		find_package(CUDAToolkit QUIET)
		if(CUDAToolkit_FOUND)
			target_sources(_native PRIVATE src/platform/win/CudaBuffer.cpp)
			target_link_libraries(_native PRIVATE CUDA::cudart_static)
			target_compile_definitions(_native PRIVATE NEURUS_BRIDGE_WITH_CUDA=1)
		endif()
	endif()
	install(TARGETS _native LIBRARY DESTINATION neurus_bridge RUNTIME DESTINATION neurus_bridge)
endif()

if(NEURUS_BRIDGE_BUILD_TESTS)
	enable_testing()
	add_executable(neurus_bridge_core_test tests/native/TestCore.cpp)
	target_link_libraries(neurus_bridge_core_test PRIVATE NeurusBridge::Core)
	add_test(NAME bridge_core COMMAND neurus_bridge_core_test)
endif()

install(TARGETS neurus_bridge_core EXPORT NeurusBridgeTargets
	ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR})
install(DIRECTORY include/ DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})
install(FILES third_party/dlpack/include/dlpack/dlpack.h DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}/dlpack)
install(FILES third_party/dlpack/LICENSE DESTINATION ${CMAKE_INSTALL_DATADIR}/NeurusBridge/licenses
	RENAME DLPack-LICENSE)
install(EXPORT NeurusBridgeTargets NAMESPACE NeurusBridge::
	DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/NeurusBridge)
configure_package_config_file(cmake/NeurusBridgeConfig.cmake.in
	${CMAKE_CURRENT_BINARY_DIR}/NeurusBridgeConfig.cmake
	INSTALL_DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/NeurusBridge)
write_basic_package_version_file(${CMAKE_CURRENT_BINARY_DIR}/NeurusBridgeConfigVersion.cmake
	VERSION ${PROJECT_VERSION} COMPATIBILITY SameMajorVersion)
install(FILES
	${CMAKE_CURRENT_BINARY_DIR}/NeurusBridgeConfig.cmake
	${CMAKE_CURRENT_BINARY_DIR}/NeurusBridgeConfigVersion.cmake
	DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/NeurusBridge)
