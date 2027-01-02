cmake_minimum_required(VERSION 3.24)
project(NeurusBridge VERSION 0.1.0 LANGUAGES CXX)
if(APPLE)
	# ObjC++ must be enabled at this scope before platform sources are generated.
	enable_language(OBJCXX)
endif()

include(GNUInstallDirs)
include(CMakePackageConfigHelpers)
option(NEURUS_BRIDGE_BUILD_PYTHON "Build the Python extension" OFF)
option(NEURUS_BRIDGE_BUILD_VULKAN "Build the Vulkan external transport library" OFF)
option(NEURUS_BRIDGE_BUILD_TESTS "Build standalone native tests" ${PROJECT_IS_TOP_LEVEL})

set(NEURUS_BRIDGE_HAS_CUDA OFF)
set(NEURUS_BRIDGE_HAS_METAL OFF)
set(NEURUS_BRIDGE_HAS_VULKAN OFF)
set(NEURUS_BRIDGE_BACKEND_TARGETS "")

add_library(neurus_bridge_core STATIC
	src/TensorSpec.cpp
	src/TensorBuffer.cpp
	src/ExternalTensor.cpp
	src/NeurusBridge.cpp
	src/Backend.cpp
	src/backends/cpu/ExternalTensor.cpp
	# The CUDA driver probe has no CUDA dependency; Core owns selection.
	src/backends/cuda/CUDAProbe.cpp
	src/backends/metal/MetalProbe.cpp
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
if(CMAKE_DL_LIBS)
	target_link_libraries(neurus_bridge_core PRIVATE ${CMAKE_DL_LIBS})
endif()
add_subdirectory(src/platforms)
add_subdirectory(src/backends)

if(NEURUS_BRIDGE_BUILD_VULKAN)
	set(NEURUS_BRIDGE_HAS_VULKAN ON)
	if(NOT TARGET Vulkan::Vulkan)
		if(UNIX AND NOT APPLE AND DEFINED ENV{VULKAN_SDK}
		   AND EXISTS "$ENV{VULKAN_SDK}/lib/VulkanLoader/lib/libvulkan.so"
		   AND NOT Vulkan_LIBRARY)
			set(Vulkan_LIBRARY "$ENV{VULKAN_SDK}/lib/VulkanLoader/lib/libvulkan.so" CACHE FILEPATH
				"Vulkan loader library" FORCE)
		endif()
		find_package(Vulkan REQUIRED)
	endif()
	add_library(neurus_bridge_vulkan STATIC
		src/VulkanInterop.cpp
		src/ExternalBuffer.cpp
		src/ExternalBufferPool.cpp
		${NEURUS_BRIDGE_VULKAN_PLATFORM_SOURCE}
	)
	add_library(NeurusBridge::Vulkan ALIAS neurus_bridge_vulkan)
	set_target_properties(neurus_bridge_vulkan PROPERTIES
		EXPORT_NAME Vulkan
		POSITION_INDEPENDENT_CODE ON
	)
	target_compile_features(neurus_bridge_vulkan PUBLIC cxx_std_20)
	target_include_directories(neurus_bridge_vulkan
		PUBLIC
			$<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
			$<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>
		PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src
	)
	target_link_libraries(neurus_bridge_vulkan PUBLIC NeurusBridge::Core Vulkan::Vulkan)
	if(WIN32)
		target_compile_definitions(neurus_bridge_vulkan PRIVATE VK_USE_PLATFORM_WIN32_KHR NOMINMAX)
	endif()
	install(TARGETS neurus_bridge_vulkan EXPORT NeurusBridgeTargets
		ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR})
endif()

if(NEURUS_BRIDGE_BUILD_PYTHON)
	set(PYBIND11_FINDPYTHON ON)
	find_package(Python REQUIRED COMPONENTS Interpreter Development.Module)
	find_package(pybind11 3 CONFIG REQUIRED)
	pybind11_add_module(_native bindings/python/Module.cpp)
	target_link_libraries(_native PRIVATE NeurusBridge::Core)
	target_include_directories(_native PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
	# The Python facade composes Core with every enabled backend target.
	foreach(backend_target IN LISTS NEURUS_BRIDGE_BACKEND_TARGETS)
		target_link_libraries(_native PRIVATE ${backend_target})
	endforeach()
	if(TARGET neurus_bridge_cuda)
		target_compile_definitions(_native PRIVATE NEURUS_BRIDGE_WITH_CUDA=1)
	endif()
	if(TARGET neurus_bridge_metal)
		target_compile_definitions(_native PRIVATE NEURUS_BRIDGE_WITH_METAL=1)
	endif()
	install(TARGETS _native LIBRARY DESTINATION neurus_bridge RUNTIME DESTINATION neurus_bridge)
endif()

if(NEURUS_BRIDGE_BUILD_TESTS)
	enable_testing()
	add_executable(neurus_bridge_core_test tests/native/TestCore.cpp)
	target_include_directories(neurus_bridge_core_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
	target_link_libraries(neurus_bridge_core_test PRIVATE NeurusBridge::Core)
	add_test(NAME bridge_core COMMAND neurus_bridge_core_test)
	if(TARGET neurus_bridge_metal)
		add_executable(neurus_bridge_metal_test tests/native/TestMetal.cpp)
		target_link_libraries(neurus_bridge_metal_test PRIVATE NeurusBridge::Metal)
		add_test(NAME bridge_metal COMMAND neurus_bridge_metal_test)
	endif()
	if(NEURUS_BRIDGE_BUILD_VULKAN)
		add_executable(neurus_bridge_vulkan_test tests/native/TestVulkanInterop.cpp)
		target_link_libraries(neurus_bridge_vulkan_test PRIVATE NeurusBridge::Vulkan)
		add_test(NAME bridge_vulkan_interop COMMAND neurus_bridge_vulkan_test)
		add_executable(neurus_bridge_vulkan_buffer_test tests/native/TestExternalBuffer.cpp)
		target_link_libraries(neurus_bridge_vulkan_buffer_test PRIVATE NeurusBridge::Vulkan)
		add_test(NAME bridge_vulkan_buffer COMMAND neurus_bridge_vulkan_buffer_test)
		if(APPLE)
			set_tests_properties(bridge_vulkan_buffer PROPERTIES ENVIRONMENT "MVK_CONFIG_USE_MTLHEAP=0")
		endif()
	endif()
	if(APPLE AND TARGET neurus_bridge_metal AND NEURUS_BRIDGE_BUILD_VULKAN)
		add_executable(neurus_bridge_metal_interop_test tests/native/TestMetalInterop.mm)
		target_compile_options(neurus_bridge_metal_interop_test PRIVATE -fobjc-arc)
		target_include_directories(neurus_bridge_metal_interop_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
		target_link_libraries(neurus_bridge_metal_interop_test PRIVATE
			NeurusBridge::Metal NeurusBridge::Vulkan "-framework Metal")
		add_test(NAME bridge_metal_interop COMMAND neurus_bridge_metal_interop_test)
		set_tests_properties(bridge_metal_interop PROPERTIES
			ENVIRONMENT "MVK_CONFIG_USE_MTLHEAP=0" SKIP_RETURN_CODE 77)
		add_test(NAME bridge_metal_config_rejected COMMAND
			neurus_bridge_metal_interop_test --expect-config-rejected)
		set_tests_properties(bridge_metal_config_rejected PROPERTIES
			ENVIRONMENT "MVK_CONFIG_USE_MTLHEAP=1" SKIP_RETURN_CODE 77)
	endif()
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
