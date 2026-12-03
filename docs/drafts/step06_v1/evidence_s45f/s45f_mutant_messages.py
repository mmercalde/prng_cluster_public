import sys, tempfile, pathlib, traceback
sys.path.insert(0, "tests"); sys.path.insert(0, ".")
import test_step23_runtree_endpoints_build as T
import execution_set, pytest
W = T._watcher_module()
src = (T.REPO / "step23_endpoints.py").read_text()
def go(name, fn):
    execution_set.clear_execution_set()
    d = pathlib.Path(tempfile.mkdtemp(dir=str(pathlib.Path("logs/s45f").resolve())))
    try:
        fn(d); print(name, "NOT RED")
    except BaseException as e:
        print(name, "RED:", type(e).__name__, str(e).replace("\n"," ")[:260])
    execution_set.clear_execution_set()
anchor = "    _check_handed_down_set(resolved, consumer=consumer, request=request)   # [s45f H1]\n"
go("h1b_set_id_ignored", lambda d: T.check_h1b_endpoint_edit_refused(d, W, False, s23_src=src.replace(anchor, "")))
orig = W.WatcherAgent._hand_down_rig_profile
def name_only(self, env, step):
    r = orig(self, env, step); env.pop("TFM_RIG_SET_ID", None); return r
W.WatcherAgent._hand_down_rig_profile = name_only
go("h1b_watcher_name_only", lambda d: T.check_h1b_endpoint_edit_refused(d, W, False))
W.WatcherAgent._hand_down_rig_profile = orig
imp = "    except Exception as e:       # [s45f R1] any import failure, not only ImportError\n"
call = "    except Exception as e:       # [s45f R1] a broken resolver: still one ERROR, rc 2\n"
mut = src.replace(imp, "    except ImportError as e:\n").replace(call, "    except ImportError as e:  # mutant\n")
for k in ("syntax", "raises"):
    go("r1_narrow_" + k, lambda d: T.check_r1_broken_resolver(d, k, s23_src=mut))
a = "                provisioning_manifest_path=a.provisioning_manifest)\n"
go("m1_cwd", lambda d: T.check_m1_one_map_rule(d, s23_src=src.replace(a, "                provisioning_manifest_path=a.provisioning_manifest,\n                repo_root=os.getcwd())\n")))
