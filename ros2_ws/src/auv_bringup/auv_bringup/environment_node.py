"""
Drive the water current of the simulator.

Stonefish keeps all currents switched off until the service `enable_currents` is called.  This node
calls it once and then sends the velocity of the selected profile (simulation/environment/currents)
as long as it runs.  It is part of the simulated world: on a real vehicle it does not exist.
"""

from __future__ import annotations

from pathlib import Path
import time
from typing import Any

from auv_bringup.scenario import project_root, simulation_module
from geometry_msgs.msg import Vector3
from rcl_interfaces.msg import ParameterDescriptor
import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from std_srvs.srv import Trigger
import yaml

VELOCITY_TOPIC = '/auv/environment/current_velocity'
ANSWER_TIMEOUT = 3.0
"""Time after which an unanswered service call is repeated [s]."""


class EnvironmentNode(Node):
    """Publish the velocity of the water, world NED [m/s]."""

    def __init__(self) -> None:
        """Read the profile and connect to the simulator."""
        super().__init__('environment_node')
        path = str(self._declare('profile_file', '', 'YAML file, empty = no current'))
        heading = float(self._declare('pipeline_heading_deg', 0.0, 'direction of the pipeline'))
        rate = float(self._declare('rate_hz', 5.0, 'rate of the velocity messages [Hz]'))
        service = str(self._declare('service', '/auv/enable_currents', 'service of the simulator'))
        if not path:
            path = str(project_root() / 'simulation' / 'environment' / 'currents' / 'calm.yaml')
        profile = yaml.safe_load(Path(path).read_text(encoding='utf-8'))
        self._model = simulation_module('auvsim.environment').CurrentModel(profile, heading)
        self._start = time.monotonic()
        self._velocity_pub = self.create_publisher(Vector3, VELOCITY_TOPIC, 10)
        self._switch = self.create_client(Trigger, service)
        self._answer: Any = None
        self._called_at = 0.0
        self._enabled = False
        self._publish()
        self.create_timer(1.0 / rate, self._publish)
        self._connect_timer = self.create_timer(0.5, self._connect)
        self.get_logger().info(f'current profile "{self._model.name}", up to '
                               f'{self._model.max_speed():.2f} m/s, waiting for {service}')

    def _declare(self, name: str, default: Any, description: str) -> Any:
        """Declare one parameter that is read only at the start and return its value."""
        return self.declare_parameter(name, default, ParameterDescriptor(
            description=description, read_only=True, dynamic_typing=True)).value

    def _publish(self) -> None:
        """Send the velocity of this moment."""
        north, east, down = self._model.velocity(time.monotonic() - self._start)
        self._velocity_pub.publish(Vector3(x=float(north), y=float(east), z=float(down)))

    def _connect(self) -> None:
        """Call `enable_currents` until the simulator has confirmed it, then never again."""
        if self._answer is not None and self._answer.done():
            result, self._answer = self._answer.result(), None
            if result is not None and result.success:
                self._enabled = True
                self._connect_timer.cancel()
                self.get_logger().info('the simulator has switched the currents on')
                return
            self.get_logger().warning('the simulator refused to switch the currents on')
        if self._answer is not None and time.monotonic() - self._called_at > ANSWER_TIMEOUT:
            self._switch.remove_pending_request(self._answer)
            self._answer = None
        if self._answer is None and self._switch.service_is_ready():
            self._answer = self._switch.call_async(Trigger.Request())
            self._called_at = time.monotonic()


def main(args: list[str] | None = None) -> None:
    """Run the node until Ctrl+C."""
    rclpy.init(args=args)
    node = EnvironmentNode()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    except RuntimeError:
        # rclpy raises RCLError when Ctrl+C closes the context while spin() builds its wait set
        if rclpy.ok():
            raise
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
