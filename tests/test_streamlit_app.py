"""Headless AppTest suite verifying all 4 pages of the Streamlit application."""

from __future__ import annotations

from pathlib import Path
import unittest

from streamlit.testing.v1 import AppTest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
APP_ENTRY = PROJECT_ROOT / "app" / "Home.py"


class TestStreamlitMultipageApp(unittest.TestCase):
    @unittest.skipUnless((PROJECT_ROOT / "data").exists(), "data directory not found")
    def test_full_multipage_user_journey(self) -> None:
        at = AppTest.from_file(str(APP_ENTRY), default_timeout=45).run()
        self.assertFalse(at.exception, msg=f"Explorer initial exception: {at.exception}")
        self.assertEqual(len(at.metric), 4)
        self.assertGreaterEqual(len(at.echarts_chart), 1)

        at.get("segmented_control")[0].set_value("Economia e vitórias").run()
        self.assertFalse(at.exception, msg=f"Explorer economy exception: {at.exception}")
        self.assertEqual(len(at.echarts_chart), 2)

        at.switch_page("views/02_model_configuration.py").run()
        self.assertFalse(at.exception, msg=f"Config initial exception: {at.exception}")
        at.slider(key="cfg_max_train_matches").set_value(1000).run()
        self.assertFalse(at.exception, msg=f"Config slider exception: {at.exception}")
        self.assertEqual(len(at.dataframe), 1)
        preview_df = at.dataframe[0].value
        self.assertEqual(preview_df.loc[0, "partidas"], 1000)

        at.switch_page("views/03_training_evaluation.py").run()
        self.assertFalse(at.exception, msg=f"Train page initial exception: {at.exception}")
        at.form_submit_button[0].click().run()
        self.assertFalse(at.exception, msg=f"Train submit exception: {at.exception}")
        self.assertEqual(len(at.session_state["trained_artifacts"]), 1)
        self.assertEqual(len(at.metric), 6)
        self.assertEqual(len(at.echarts_chart), 4)

        at.switch_page("views/04_round_simulator.py").run()
        self.assertFalse(at.exception, msg=f"Simulator initial exception: {at.exception}")
        at.selectbox(key="sim_preset_name").select("Eco CT vs Full Buy TR (R5)").run()
        at.button(key="btn_apply_preset").click().run()
        at.form_submit_button[0].click().run()
        self.assertFalse(at.exception, msg=f"Simulator submit exception: {at.exception}")
        self.assertEqual(len(at.metric), 4)
        self.assertEqual(len(at.echarts_chart), 1)
        self.assertEqual(len(at.dataframe), 1)


if __name__ == "__main__":
    unittest.main()
