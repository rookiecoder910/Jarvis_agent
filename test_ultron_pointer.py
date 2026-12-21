"""No real pointer input or desktop automation in these tests."""
import unittest
from unittest.mock import Mock, call, patch

from jarvis_brain import ActionRunner
from ultron_pointer import mouse


class PointerTests(unittest.TestCase):
    def setUp(self):
        self.driver = Mock(PAUSE=0.1)
        self.driver.position.return_value = (340, 250)
        self.enterContext(patch.dict("sys.modules", pyautogui=self.driver))
        self.show = self.enterContext(patch("ultron_pointer.halo.show"))
        self.actions = ActionRunner(Mock(), Mock())

    def test_programmatic_move_and_clicks_without_camera(self):
        self.assertIs(self.actions.mouse, mouse)
        self.actions.mouse.move_to(100, 200)
        self.driver.moveTo.assert_called_once_with(100, 200, _pause=False)
        self.show.assert_called_once_with(100, 200, click=False)
        for button in ("primary", "left", "right", "middle"):
            self.actions.mouse.click(123, 321, button=button)
            self.driver.click.assert_called_with(123, 321, button=button, _pause=False)
            self.show.assert_called_with(123, 321, click=True)
        self.driver.position.assert_not_called()
        self.actions.mouse.click()
        self.driver.position.assert_called_once_with()
        self.show.assert_called_with(340, 250, click=True)
        self.assertEqual(self.show.call_count, 6)
        self.assertEqual(self.driver.PAUSE, 0.1)

    def test_failed_or_invalid_input_has_no_indicator(self):
        self.driver.click.side_effect = RuntimeError("fail safe")
        self.driver.moveTo.side_effect = RuntimeError("fail safe")
        with self.assertRaises(RuntimeError):
            mouse.move_to(10, 20)
        with self.assertRaises(RuntimeError):
            mouse.click(10, 20)
        with self.assertRaises(ValueError):
            mouse.click(1)
        with self.assertRaises(ValueError):
            mouse.click(button="invalid")
        self.driver.click.assert_called_once()
        self.show.assert_not_called()

    def test_no_interception_of_unrelated_input(self):
        self.driver.moveTo(1, 2)
        self.driver.click()
        self.actions.key("volumeup")
        self.show.assert_not_called()
        self.driver.position.assert_not_called()

    def test_indicator_failure_does_not_repeat_click(self):
        self.show.side_effect = RuntimeError("overlay unavailable")
        mouse.click(12, 34)
        self.driver.click.assert_called_once()
