# CPU is always built into Core. Optional backends are linked as whole archives
# so their static provider registrations are retained in native and Python consumers.
if(WIN32 OR (UNIX AND NOT APPLE))
	find_package(CUDAToolkit QUIET)
	if(CUDAToolkit_FOUND)
		add_library(neurus_bridge_cuda_backend STATIC
			cuda/ExternalTensor.cpp cuda/CUDAProbe.cpp cuda/Provider.cpp)
		set_target_properties(neurus_bridge_cuda_backend PROPERTIES
			EXPORT_NAME CUDABackend POSITION_INDEPENDENT_CODE ON)
		target_compile_features(neurus_bridge_cuda_backend PUBLIC cxx_std_20)
		target_include_directories(neurus_bridge_cuda_backend PUBLIC
			$<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/../../include>
			$<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>
			PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/..)
		if(WIN32)
			target_link_libraries(neurus_bridge_cuda_backend PUBLIC NeurusBridge::Core CUDA::cudart_static)
		else()
			target_link_libraries(neurus_bridge_cuda_backend PUBLIC NeurusBridge::Core CUDA::cudart)
		endif()
		add_library(neurus_bridge_cuda INTERFACE)
		add_library(NeurusBridge::CUDA ALIAS neurus_bridge_cuda)
		set_target_properties(neurus_bridge_cuda PROPERTIES EXPORT_NAME CUDA)
		target_link_libraries(neurus_bridge_cuda INTERFACE
			"$<BUILD_INTERFACE:$<LINK_LIBRARY:WHOLE_ARCHIVE,neurus_bridge_cuda_backend>>"
			"$<INSTALL_INTERFACE:$<LINK_LIBRARY:WHOLE_ARCHIVE,NeurusBridge::CUDABackend>>")
		install(TARGETS neurus_bridge_cuda neurus_bridge_cuda_backend EXPORT NeurusBridgeTargets
			ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR})
		set(NEURUS_BRIDGE_HAS_CUDA ON PARENT_SCOPE)
		list(APPEND NEURUS_BRIDGE_BACKEND_TARGETS neurus_bridge_cuda)
		set(NEURUS_BRIDGE_BACKEND_TARGETS "${NEURUS_BRIDGE_BACKEND_TARGETS}" PARENT_SCOPE)
	endif()
endif()

if(APPLE)
	add_library(neurus_bridge_metal_backend STATIC
		metal/ExternalTensor.cpp metal/MetalProbe.cpp metal/Provider.cpp)
	set_target_properties(neurus_bridge_metal_backend PROPERTIES
		EXPORT_NAME MetalBackend POSITION_INDEPENDENT_CODE ON)
	target_compile_features(neurus_bridge_metal_backend PUBLIC cxx_std_20)
	target_include_directories(neurus_bridge_metal_backend PUBLIC
		$<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/../../include>
		$<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>
		PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/..)
	target_link_libraries(neurus_bridge_metal_backend PUBLIC NeurusBridge::Core)
	add_library(neurus_bridge_metal INTERFACE)
	add_library(NeurusBridge::Metal ALIAS neurus_bridge_metal)
	set_target_properties(neurus_bridge_metal PROPERTIES EXPORT_NAME Metal)
	target_link_libraries(neurus_bridge_metal INTERFACE
		"$<BUILD_INTERFACE:$<LINK_LIBRARY:WHOLE_ARCHIVE,neurus_bridge_metal_backend>>"
		"$<INSTALL_INTERFACE:$<LINK_LIBRARY:WHOLE_ARCHIVE,NeurusBridge::MetalBackend>>")
	install(TARGETS neurus_bridge_metal neurus_bridge_metal_backend EXPORT NeurusBridgeTargets
		ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR})
	set(NEURUS_BRIDGE_HAS_METAL ON PARENT_SCOPE)
	list(APPEND NEURUS_BRIDGE_BACKEND_TARGETS neurus_bridge_metal)
	set(NEURUS_BRIDGE_BACKEND_TARGETS "${NEURUS_BRIDGE_BACKEND_TARGETS}" PARENT_SCOPE)
	list(APPEND NEURUS_BRIDGE_BACKEND_PYTHON_SOURCES
		${CMAKE_CURRENT_SOURCE_DIR}/metal/PythonBinding.cpp)
	set(NEURUS_BRIDGE_BACKEND_PYTHON_SOURCES "${NEURUS_BRIDGE_BACKEND_PYTHON_SOURCES}" PARENT_SCOPE)
endif()
