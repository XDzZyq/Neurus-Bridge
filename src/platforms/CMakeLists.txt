if(WIN32)
	target_sources(neurus_bridge_core PRIVATE
		win/Allocation.cpp
		win/NativeHandle.cpp
		win/DynamicLibrary.cpp
		Metal.cpp)
	set(NEURUS_BRIDGE_VULKAN_PLATFORM_SOURCE
		"${CMAKE_CURRENT_SOURCE_DIR}/win/VulkanExternalMemory.cpp" PARENT_SCOPE)
elseif(APPLE)
	enable_language(OBJCXX)
	target_sources(neurus_bridge_core PRIVATE
		mac/Allocation.cpp
		mac/NativeHandle.cpp
		mac/DynamicLibrary.cpp
		mac/Metal.mm)
	target_compile_options(neurus_bridge_core PRIVATE "$<$<COMPILE_LANGUAGE:OBJCXX>:-fobjc-arc>")
	target_link_libraries(neurus_bridge_core PRIVATE "-framework Metal" "-framework Foundation")
	set(NEURUS_BRIDGE_VULKAN_PLATFORM_SOURCE
		"${CMAKE_CURRENT_SOURCE_DIR}/mac/VulkanExternalMemory.cpp" PARENT_SCOPE)
elseif(CMAKE_SYSTEM_NAME STREQUAL "Linux")
	target_sources(neurus_bridge_core PRIVATE
		linux/Allocation.cpp
		linux/NativeHandle.cpp
		linux/DynamicLibrary.cpp
		Metal.cpp)
	set(NEURUS_BRIDGE_VULKAN_PLATFORM_SOURCE
		"${CMAKE_CURRENT_SOURCE_DIR}/linux/VulkanExternalMemory.cpp" PARENT_SCOPE)
else()
	message(FATAL_ERROR "NeurusBridge has no platform implementation for ${CMAKE_SYSTEM_NAME}")
endif()
