import os
import sys
import tempfile
import types
import unittest
from unittest import mock

from blackhc import project


class TestSearchDir(unittest.TestCase):
    def test_get_search_dir_uses_main_file(self):
        fake_main = types.SimpleNamespace(__file__="/tmp/some_project/scripts/run.py")
        with mock.patch.dict(sys.modules, {"__main__": fake_main}):
            self.assertEqual(
                project.get_search_dir(),
                os.path.dirname(os.path.abspath("/tmp/some_project/scripts/run.py")),
            )

    def test_get_search_dir_uses_notebook_file_when_no_dunder_file(self):
        fake_main = types.SimpleNamespace(__vsc_ipynb_file__="/tmp/my_repo/notebooks/exp.ipynb")
        with mock.patch.dict(sys.modules, {"__main__": fake_main}):
            self.assertEqual(
                project.get_search_dir(),
                os.path.dirname(os.path.abspath("/tmp/my_repo/notebooks/exp.ipynb")),
            )

    def test_get_search_dir_uses_jupyter_session_when_available(self):
        fake_main = types.SimpleNamespace(__session__="/tmp/my_repo/notebooks/lab.ipynb")
        with mock.patch.dict(sys.modules, {"__main__": fake_main}):
            self.assertEqual(
                project.get_search_dir(),
                os.path.dirname(os.path.abspath("/tmp/my_repo/notebooks/lab.ipynb")),
            )

    def test_get_search_dir_falls_back_to_cwd(self):
        fake_main = types.SimpleNamespace()
        with mock.patch.dict(sys.modules, {"__main__": fake_main}):
            self.assertEqual(project.get_search_dir(), os.getcwd())

    def test_infer_and_set_project_dir_prefers_main_file_over_cwd(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            project_root = os.path.realpath(os.path.join(tmpdir, "my_project"))
            scripts_dir = os.path.join(project_root, "scripts")
            other_cwd = os.path.realpath(os.path.join(tmpdir, "elsewhere"))
            os.makedirs(scripts_dir)
            os.makedirs(other_cwd)
            script_path = os.path.join(scripts_dir, "train.py")

            fake_main = types.SimpleNamespace(__file__=script_path)
            with (
                mock.patch.dict(sys.modules, {"__main__": fake_main}),
                mock.patch("os.getcwd", return_value=other_cwd),
                mock.patch.object(project, "get_git_working_dir", return_value=None),
                mock.patch.object(project, "set_project_dir") as mock_set,
            ):
                project.infer_and_set_project_dir()
                mock_set.assert_called_once_with(project_root)


if __name__ == "__main__":
    unittest.main()
