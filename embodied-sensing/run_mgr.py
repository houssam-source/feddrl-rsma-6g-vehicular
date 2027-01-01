from awhs_unified.eval.manager_eval import manager_eval

r = manager_eval(smoke=False, do_train=True, vram_cap=2.1)
for k, v in r.items():
    if k != "meta":
        print(k, ":", str(v)[:400])
