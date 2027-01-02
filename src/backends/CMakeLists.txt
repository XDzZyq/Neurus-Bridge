# Backend targets are independent of the platform layer and of each other.
# Each block checks only its own build capability, so one platform may build
# several backend targets in the same configuration. CPU is built into Core
# (always available) and lives in cpu/.

if(WIN32 OR (UNIX AND NOT APPLE))
	find_package(CUDAToolkit QUIET)
	if(CUDAToolkit_FOUND)
		add_library(neurus_bridge_cuda STATIC
			cuda/ExternalTensor.cpp
		)
		add_library(NeurusBridge::CUDA ALIAS neurus_bridge_cuda)
		set_target_properties(neurus_bridge_cuda PROPERTIES
			EXPORT_NAME CUDA
			POSITION_INDEPENDENT_CODE ON
		)
		target_compile_features(neurus_bridge_cuda PUBLIC cxx_std_20)
		target_compile_definitions(neurus_bridge_cuda PUBLIC NEURUS_BRIDGE_WITH_CUDA=1)
		target_include_directories(neurus_bridge_cuda
			PUBLIC
				$<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/../../include>
				$<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>
			PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/..
		)
		if(WIN32)
			target_link_libraries(neurus_bridge_cuda PUBLIC NeurusBridge::Core CUDA::cudart_static)
		else()
			target_link_libraries(neurus_bridge_cuda PUBLIC NeurusBridge::Core CUDA::cudart)
		endif()
		install(TARGETS neurus_bridge_cuda EXPORT NeurusBridgeTargets
			ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR})
		set(NEURUS_BRIDGE_HAS_CUDA ON PARENT_SCOPE)
		list(APPEND NEURUS_BRIDGE_BACKEND_TARGETS neurus_bridge_cuda)
		set(NEURUS_BRIDGE_BACKEND_TARGETS "${NEURUS_BRIDGE_BACKEND_TARGETS}" PARENT_SCOPE)
	endif()
endif()

if(APPLE)
	add_library(neurus_bridge_metal STATIC
		metal/ExternalTensor.cpp
	)
	add_library(NeurusBridge::Metal ALIAS neurus_bridge_metal)
	set_target_properties(neurus_bridge_metal PROPERTIES
		EXPORT_NAME Metal
		POSITION_INDEPENDENT_CODE ON
	)
	target_compile_features(neurus_bridge_metal PUBLIC cxx_std_20)
	target_compile_definitions(neurus_bridge_metal PUBLIC NEURUS_BRIDGE_WITH_METAL=1)
	target_include_directories(neurus_bridge_metal
		PUBLIC
			$<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/../../include>
			$<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>
		PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/..
	)
	target_link_libraries(neurus_bridge_metal PUBLIC NeurusBridge::Core)
	install(TARGETS neurus_bridge_metal EXPORT NeurusBridgeTargets
		ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR})
	set(NEURUS_BRIDGE_HAS_METAL ON PARENT_SCOPE)
	list(APPEND NEURUS_BRIDGE_BACKEND_TARGETS neurus_bridge_metal)
	set(NEURUS_BRIDGE_BACKEND_TARGETS "${NEURUS_BRIDGE_BACKEND_TARGETS}" PARENT_SCOPE)
endif()
