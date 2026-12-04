"""
Resolve an ACE2 inference YAML template into a runnable config, without ever
modifying the template itself.

The committed configs (pressure_level_vars_config.yaml,
pressure_level_segment_template_config.yaml, ...) hold placeholder paths. The
run scripts call this once per fme.ace.inference call to write a throwaway copy
with the machine paths (from ACE2_DATA in machines/<machine>.sh) and any
per-run settings filled in.

--ace2-data sets the two paths every run needs:
    checkpoint_path                  = <data>/checkpoint/ace2_era5_ckpt.tar
    forcing_loader.dataset.data_path = <data>/forcing_data

Any number of key=value overrides follow. Keys are dotted paths into the YAML
(missing levels are created). Values are parsed as YAML, so numbers become
numbers, true/false become bools, and a YAML flow mapping replaces a whole
block, e.g.
    initial_condition="{path: /x/restart.nc, engine: netcdf4}"
replaces initial_condition entirely (dropping the template's start_indices).

After the overrides, forward_steps_in_memory is clamped to n_forward_steps, so
a short run (e.g. a spin-up shorter than the template's in-memory chunk) still
gets a valid config.

Usage:
    python3 resolve_config.py <template.yaml> <out.yaml> --ace2-data <ACE2_DATA> [key=value ...]

Example:
    python3 resolve_config.py pressure_level_segment_template_config.yaml /tmp/seg.yaml \
        --ace2-data /global/cfs/cdirs/m2637/ace2_forcing/ace2-era5/data \
        experiment_dir=/path/to/segment_0003 n_forward_steps=1464
"""
import argparse
import yaml

parser = argparse.ArgumentParser(description="Write a resolved copy of an ACE2 inference YAML template.")
parser.add_argument("template", help="input YAML template (never modified)")
parser.add_argument("output", help="resolved YAML to write")
parser.add_argument("--ace2-data", required=True, help="ACE2_DATA holding checkpoint/ and forcing_data/")
parser.add_argument("overrides", nargs="*", metavar="key=value", help="dotted-key overrides, values parsed as YAML")
# Intermixed: plain parse_args() rejects key=value overrides that come after
# --ace2-data, which is the order the run scripts and the Usage above use
args = parser.parse_intermixed_args()

with open(args.template) as f:
    cfg = yaml.safe_load(f)

# Machine paths, needed by every run
cfg["checkpoint_path"] = f"{args.ace2_data}/checkpoint/ace2_era5_ckpt.tar"
cfg["forcing_loader"]["dataset"]["data_path"] = f"{args.ace2_data}/forcing_data"

# Per-run overrides: walk the dotted key down, creating levels as needed, then set the leaf
for item in args.overrides:
    if "=" not in item:
        raise SystemExit(f"ERROR: override '{item}' is not key=value, exiting...")
    key, value = item.split("=", 1)
    *parents, leaf = key.split(".")
    node = cfg
    for p in parents:
        node = node.setdefault(p, {})
    node[leaf] = yaml.safe_load(value)

# fme can't hold more steps in memory than it runs
if "forward_steps_in_memory" in cfg and "n_forward_steps" in cfg:
    cfg["forward_steps_in_memory"] = min(cfg["forward_steps_in_memory"], cfg["n_forward_steps"])

with open(args.output, "w") as f:
    yaml.safe_dump(cfg, f, sort_keys=False)

print(f"Resolved {args.template} -> {args.output}")
print(f"  checkpoint_path: {cfg['checkpoint_path']}")
print(f"  forcing data_path: {cfg['forcing_loader']['dataset']['data_path']}")
for item in args.overrides:
    print(f"  {item}")
