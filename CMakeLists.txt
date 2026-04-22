cmake_minimum_required(VERSION 3.8)
project(rodeo_controller)

if(CMAKE_COMPILER_IS_GNUCXX OR CMAKE_CXX_COMPILER_ID MATCHES "Clang")
    add_compile_options(-Wall -Wextra -Wpedantic)
endif()

# Find dependencies
find_package(ament_cmake REQUIRED)
find_package(rclpy REQUIRED)
find_package(nav_msgs REQUIRED)
find_package(geometry_msgs REQUIRED)
find_package(std_msgs REQUIRED)
find_package(visualization_msgs REQUIRED)
find_package(rosidl_default_generators REQUIRED)
find_package(CURL REQUIRED)


# Install launch files
install(DIRECTORY launch/
    DESTINATION share/${PROJECT_NAME}/launch
)

install(DIRECTORY resource/
    DESTINATION share/${PROJECT_NAME}/resource
)

install(PROGRAMS
    src/ui.py
    DESTINATION lib/${PROJECT_NAME}
    RENAME ui
)

install(PROGRAMS
    src/teleop.py
    DESTINATION lib/${PROJECT_NAME}
    RENAME policy_teleop
)

install(PROGRAMS
    src/ui_real.py
    DESTINATION lib/${PROJECT_NAME}
    RENAME ui_real
)

# Install resource marker for ament
install(FILES resource/${PROJECT_NAME}
    DESTINATION share/ament_index/resource_index/packages
)
if(BUILD_TESTING)
    find_package(ament_lint_auto REQUIRED)
    ament_lint_auto_find_test_dependencies()
endif()

ament_package()
