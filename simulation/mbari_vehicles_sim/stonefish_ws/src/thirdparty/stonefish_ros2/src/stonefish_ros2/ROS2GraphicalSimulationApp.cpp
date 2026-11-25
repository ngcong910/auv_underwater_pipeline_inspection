/*    
    This file is a part of stonefish_ros2.

    stonefish_ros2 is free software: you can redistribute it and/or modify
    it under the terms of the GNU General Public License as published by
    the Free Software Foundation, either version 3 of the License, or
    (at your option) any later version.

    stonefish_ros2 is distributed in the hope that it will be useful,
    but WITHOUT ANY WARRANTY; without even the implied warranty of
    MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
    GNU General Public License for more details.

    You should have received a copy of the GNU General Public License
    along with this program.  If not, see <https://www.gnu.org/licenses/>.
*/

//
//  ROS2GraphicalSimulationApp.cpp
//  stonefish_ros2
//
//  Created by Patryk Cieslak on 02/10/23.
//  Copyright (c) 2023-2026 Patryk Cieslak. All rights reserved.
//

#include <cstdlib>
#include <cstdio>
#include "graphics/OpenGLTrackball.h"
#include "stonefish_ros2/ROS2SimulationManager.h"
#include "stonefish_ros2/ROS2GraphicalSimulationApp.h"

namespace sf
{

ROS2GraphicalSimulationApp::ROS2GraphicalSimulationApp(std::string title, std::string dataPath, RenderSettings s, HelperSettings h, std::unique_ptr<ROS2SimulationManager> sim)
    : GraphicalSimulationApp(title, dataPath, s, h, std::move(sim)), cleanedUp_{false}
{
}

void ROS2GraphicalSimulationApp::Startup()
{
    Init();
    StartSimulation();
    // Optional observer-view center; leaves robot-mounted cameras unchanged.
    if (const char* center = std::getenv("STONEFISH_VIEW_CENTER"))
    {
        float x, y, z;
        if (std::sscanf(center, "%f %f %f", &x, &y, &z) == 3)
            GetTrackball()->MoveCenter(glm::vec3(x, y, z + 1.0f));
    }

}

void ROS2GraphicalSimulationApp::Tick()
{
    LoopInternal();
    if(state_ == SimulationState::FINISHED)
    {
        Shutdown();
        rclcpp::shutdown();
    }
}

void ROS2GraphicalSimulationApp::Shutdown()
{
    if (!cleanedUp_)
    {
        // Join the physics thread and release scenario resources before destroying GL.
        StopSimulation();
        GetSimulationManager()->DestroyScenario();
        CleanUp();
        cleanedUp_ = true;
    }
}

}