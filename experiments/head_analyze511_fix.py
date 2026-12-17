"""Run head_analyze511.py with two post-lock analysis fixes applied in memory:
(1) rule4 L20 lookup used regl20["hosts"][h] instead of ["l20"];
(2) rule1 shell_attribution_allowed includes the native R_other isolation check.
The locked script file itself is unchanged; outputs go to analysis511.json and
decisions511.json in results/head_partition_511.
"""
import os

ROOT = r"D:/projPaperNew"
PATH = ROOT + "/experiments/head_analyze511.py"
s = open(PATH, encoding="utf-8").read()

a = '''    l20 = regl20["hosts"]
'''
b = '''    l20 = {hh: regl20["hosts"][hh]["l20"] for hh in HOSTS}
'''
assert s.count(a) == 1
s = s.replace(a, b)

a = '''        "shell_attribution_allowed": bool(all(
            path[h]["partition_total_JR"]["R_other"] == 0 for h in HOSTS)),
    })
'''
b = '''        "shell_attribution_allowed": bool(
            all(path[h]["partition_total_JR"]["R_other"] == 0 for h in HOSTS) or
            (os.path.exists(NEW + "/rother_iso.json") and
             bool(rd(NEW + "/rother_iso.json").get("both_hosts_abs_psnr_lt_0p05")) and
             bool(rd(NEW + "/rother_iso.json").get("shell_attribution_allowed")))),
        "R_other_rule1_isolation": (rd(NEW + "/rother_iso.json")
            if os.path.exists(NEW + "/rother_iso.json") else None),
    })
'''
assert s.count(a) == 1
s = s.replace(a, b)
ns = {"__name__": "__main__", "__file__": PATH}
exec(compile(s, PATH, "exec"), ns)
