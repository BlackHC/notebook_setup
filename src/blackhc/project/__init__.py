import sys
import os
import cgitb

project_dir = None
original_dir = None


def set_project_dir(new_project_dir):
    global original_dir
    global project_dir

    if not original_dir:
        original_dir = os.getcwd()

    if project_dir:
        old_src_path = get_src_path(project_dir)
        if old_src_path in sys.path:
            sys.path.remove(old_src_path)

    project_dir = new_project_dir

    if not project_dir:
        print(
            "Neither src found as subdirectory in %s nor was a notebooks directory found!"
            % original_dir,
            file=sys.stderr,
        )
        return

    src_path = get_src_path(project_dir)
    if src_path not in sys.path:
        sys.path.append(src_path)
        print("Appended %s to paths" % src_path, file=sys.stderr)

    switch_to_project_dir()


def switch_to_project_dir():
    os.chdir(project_dir)
    print("Switched to directory %s" % project_dir, file=sys.stderr)


def get_src_path(project_dir):
    src_dir = os.path.join(project_dir, 'src')

    # Check if the src dir exists
    if os.path.isdir(src_dir):
        return src_dir

    # Otherwise, we might be in new-style project, so return the project dir
    return project_dir


# Inspired by https://stackoverflow.com/questions/19687394/python-script-to-determine-if-a-directory-is-a-git-repository
def get_git_working_dir(path):
    try:
        import git
    except ImportError:
        return None

    try:
        repo = git.Repo(path, search_parent_directories=True)
        return repo.working_tree_dir
    except (git.exc.InvalidGitRepositoryError, git.exc.NoSuchPathError):
        return None


def get_cookiecutter_project_path(seed_path):
    # Check if we are within a notebooks or scripts sub path
    seed_path = os.path.abspath(seed_path)
    path = seed_path
    while not os.path.ismount(path):
        if os.path.basename(path) in ["notebooks", "scripts"]:
            project_dir = os.path.dirname(path)
            return project_dir
        parent = os.path.dirname(path)
        if parent == path:
            break
        path = parent

    # Check if we are at the root. And there is a src subdirectory.
    if os.path.isdir(os.path.join(seed_path, "src")):
        return seed_path

    return None


def get_notebook_dir():
    """Return the directory containing the active notebook, if discoverable."""
    notebook_path = None
    try:
        from IPython import get_ipython

        ipython = get_ipython()
        if ipython is not None:
            notebook_path = ipython.user_ns.get("__vsc_ipynb_file__")
    except Exception:
        pass

    if not notebook_path:
        main_module = sys.modules.get("__main__")
        notebook_path = getattr(main_module, "__vsc_ipynb_file__", None)

    if not notebook_path:
        session_name = os.environ.get("JPY_SESSION_NAME")
        if session_name:
            candidate = os.path.abspath(session_name)
            if os.path.exists(candidate):
                notebook_path = candidate

    if notebook_path:
        candidate = os.path.abspath(notebook_path)
        if os.path.isdir(candidate):
            return candidate
        parent = os.path.dirname(candidate)
        if os.path.isdir(parent):
            return parent

    return None


def get_main_script_dir():
    """Return the directory containing __main__.__file__, if available."""
    main_module = sys.modules.get("__main__")
    main_file = getattr(main_module, "__file__", None)
    if not main_file:
        return None

    candidate = os.path.dirname(os.path.abspath(main_file))
    if os.path.isdir(candidate):
        return candidate

    return None


def get_search_dirs():
    """Return candidate starting directories to search for the project root."""
    candidates = []
    if is_run_from_ipython():
        notebook_dir = get_notebook_dir()
        if notebook_dir:
            candidates.append(notebook_dir)
        candidates.append(os.getcwd())
        script_dir = get_main_script_dir()
        if script_dir:
            candidates.append(script_dir)
    else:
        script_dir = get_main_script_dir()
        if script_dir:
            candidates.append(script_dir)
        candidates.append(os.getcwd())

    seen = set()
    unique_candidates = []
    for path in candidates:
        norm = os.path.abspath(path)
        if norm not in seen:
            seen.add(norm)
            unique_candidates.append(norm)
    return unique_candidates


def infer_project_dir(search_dirs=None):
    """Infer the project root directory from candidate search directories."""
    if search_dirs is None:
        search_dirs = get_search_dirs()

    for start_dir in search_dirs:
        found = get_git_working_dir(start_dir) or get_cookiecutter_project_path(start_dir)
        if found:
            return found

    return None


def infer_and_set_project_dir():
    set_project_dir(infer_project_dir())


def echo_magic(magic):
    from IPython import get_ipython

    ipython = get_ipython()
    print("%%%s" % magic, file=sys.stderr)
    ipython.magic(magic)


def setup_autoreload():
    echo_magic("load_ext autoreload")
    echo_magic("autoreload 3")


_is_run_from_ipython = None


def is_run_from_ipython():
    global _is_run_from_ipython

    if _is_run_from_ipython is not None:
        return _is_run_from_ipython

    try:
        # noinspection PyUnresolvedReferences
        __IPYTHON__
        _is_run_from_ipython = True
    except NameError:
        _is_run_from_ipython = False

    return _is_run_from_ipython


def enable_detailed_tracebacks():
    cgitb.enable(format="text")
