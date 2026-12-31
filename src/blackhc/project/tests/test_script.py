from pyfakefs import fake_filesystem
from blackhc import project
import os
import sys
import types


def test_get_cookiecutter_project_path_from_notebooks(fs: fake_filesystem.FakeFilesystem):
    fs.create_dir('/tmp/blackhc.project/notebooks')
    assert (project.get_cookiecutter_project_path('/tmp/blackhc.project/notebooks') == os.path.abspath(
        '/tmp/blackhc.project'))


def test_get_cookiecutter_project_path_from_scripts(fs: fake_filesystem.FakeFilesystem):
    fs.create_dir('/tmp/blackhc.project/scripts')
    assert (project.get_cookiecutter_project_path('/tmp/blackhc.project/scripts') == os.path.abspath(
        '/tmp/blackhc.project'))


def test_get_cookiecutter_project_path_with_src(fs: fake_filesystem.FakeFilesystem):
    fs.create_dir('/tmp/blackhc.project/src')
    assert (
            project.get_cookiecutter_project_path('/tmp/blackhc.project/') == os.path.abspath('/tmp/blackhc.project'))


def test_get_cookiecutter_project_path_without_src(fs: fake_filesystem.FakeFilesystem):
    fs.create_dir('/tmp/blackhc.project')
    assert project.get_cookiecutter_project_path('/tmp/blackhc.project/') is None


def test_infer_project_dir_prefers_main_file_over_cwd(tmp_path, monkeypatch):
    proj_a = tmp_path / 'proj_a'
    script_file = proj_a / 'scripts' / 'train.py'
    script_file.parent.mkdir(parents=True)
    script_file.write_text('# script\n')

    other_dir = tmp_path / 'outside'
    other_dir.mkdir()

    fake_main = types.SimpleNamespace(__file__=str(script_file))
    monkeypatch.setitem(sys.modules, '__main__', fake_main)
    monkeypatch.setattr(project, 'is_run_from_ipython', lambda: False)
    monkeypatch.setattr(project, 'get_git_working_dir', lambda p: None)
    monkeypatch.chdir(other_dir)

    assert project.get_search_dirs() == [str(script_file.parent), str(other_dir)]
    assert project.infer_project_dir() == str(proj_a)


def test_infer_project_dir_falls_back_to_cwd_when_main_outside_project(tmp_path, monkeypatch):
    runner_dir = tmp_path / 'site-packages' / 'runner'
    runner_dir.mkdir(parents=True)
    runner_file = runner_dir / '__main__.py'
    runner_file.write_text('# runner\n')

    proj = tmp_path / 'my_project'
    (proj / 'src').mkdir(parents=True)

    fake_main = types.SimpleNamespace(__file__=str(runner_file))
    monkeypatch.setitem(sys.modules, '__main__', fake_main)
    monkeypatch.setattr(project, 'is_run_from_ipython', lambda: False)
    monkeypatch.setattr(project, 'get_git_working_dir', lambda p: None)
    monkeypatch.chdir(proj)

    assert project.infer_project_dir() == str(proj)


def test_infer_project_dir_uses_notebook_file_path_in_ipython(tmp_path, monkeypatch):
    proj_a = tmp_path / 'proj_a'
    nb_file = proj_a / 'notebooks' / 'analysis.ipynb'
    nb_file.parent.mkdir(parents=True)
    nb_file.write_text('{}')

    proj_b = tmp_path / 'proj_b'
    (proj_b / 'src').mkdir(parents=True)

    fake_main = types.SimpleNamespace(__vsc_ipynb_file__=str(nb_file))
    monkeypatch.setitem(sys.modules, '__main__', fake_main)
    monkeypatch.setattr(project, 'is_run_from_ipython', lambda: True)
    monkeypatch.setattr(project, 'get_git_working_dir', lambda p: None)
    monkeypatch.delenv('JPY_SESSION_NAME', raising=False)
    monkeypatch.chdir(proj_b)

    assert project.get_notebook_dir() == str(nb_file.parent)
    assert project.infer_project_dir() == str(proj_a)


def test_infer_project_dir_uses_jpy_session_name_in_ipython(tmp_path, monkeypatch):
    proj = tmp_path / 'jupyter_proj'
    nb_file = proj / 'notebooks' / 'demo.ipynb'
    nb_file.parent.mkdir(parents=True)
    nb_file.write_text('{}')

    outside = tmp_path / 'outside'
    outside.mkdir()

    fake_main = types.SimpleNamespace()
    monkeypatch.setitem(sys.modules, '__main__', fake_main)
    monkeypatch.setattr(project, 'is_run_from_ipython', lambda: True)
    monkeypatch.setattr(project, 'get_git_working_dir', lambda p: None)
    monkeypatch.setenv('JPY_SESSION_NAME', str(nb_file))
    monkeypatch.chdir(outside)

    assert project.get_notebook_dir() == str(nb_file.parent)
    assert project.infer_project_dir() == str(proj)


def test_infer_project_dir_uses_cwd_in_notebook_without_notebook_path(tmp_path, monkeypatch):
    proj = tmp_path / 'nb_proj'
    nb_dir = proj / 'notebooks'
    nb_dir.mkdir(parents=True)

    other_proj = tmp_path / 'launcher_proj'
    launcher = other_proj / 'scripts' / 'launcher.py'
    launcher.parent.mkdir(parents=True)
    launcher.write_text('# launcher\n')

    fake_main = types.SimpleNamespace(__file__=str(launcher))
    monkeypatch.setitem(sys.modules, '__main__', fake_main)
    monkeypatch.setattr(project, 'is_run_from_ipython', lambda: True)
    monkeypatch.setattr(project, 'get_git_working_dir', lambda p: None)
    monkeypatch.delenv('JPY_SESSION_NAME', raising=False)
    monkeypatch.chdir(nb_dir)

    assert project.get_notebook_dir() is None
    assert project.get_search_dirs()[0] == str(nb_dir)
    assert project.infer_project_dir() == str(proj)
