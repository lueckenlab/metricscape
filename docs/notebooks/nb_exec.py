import base64
import io
import sys
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import nbformat as nbf
from IPython.core.interactiveshell import InteractiveShell
from IPython.utils.capture import capture_output

nb = nbf.read(sys.argv[1], as_version=4)
shell = InteractiveShell.instance()
n_err = count = n_fig = 0
for cell in nb.cells:
    if cell.cell_type != "code":
        continue
    count += 1
    with capture_output() as cap:
        res = shell.run_cell(cell.source, store_history=False)
    out = []
    stdout = cap.stdout
    if res.result is not None and stdout.lstrip().startswith("Out["):
        stdout = ""  # the displayhook echo; kept as an execute_result below
    if stdout:
        out.append(nbf.v4.new_output("stream", name="stdout", text=stdout))
    if res.error_in_exec is not None:
        n_err += 1
        print("ERROR:", cell.source.strip().splitlines()[0][:60], "->", res.error_in_exec)
        out.append(
            nbf.v4.new_output(
                "error",
                ename=type(res.error_in_exec).__name__,
                evalue=str(res.error_in_exec),
                traceback=[str(res.error_in_exec)],
            )
        )
    elif res.result is not None and not cell.source.rstrip().endswith(";"):
        data, meta = shell.display_formatter.format(res.result)
        out.append(nbf.v4.new_output("execute_result", data=data, metadata=meta, execution_count=count))
    for num in plt.get_fignums():
        fig = plt.figure(num)
        buf = io.BytesIO()
        fig.savefig(buf, format="png", dpi=110, bbox_inches="tight")
        out.append(
            nbf.v4.new_output(
                "display_data", data={"image/png": base64.b64encode(buf.getvalue()).decode()}, metadata={}
            )
        )
        plt.close(fig)
        n_fig += 1
    cell.outputs = out
    cell.execution_count = count
nbf.write(nb, sys.argv[1])
print("code cells:", count, "| errors:", n_err, "| figures:", n_fig)
