# Guide: from importing cluster data to spectrogram plots

This guide will take you through all the major features of the package by going through the process of importing cluster data, preparing parameters, and running the simulation through to using the simulation data to produce plots such as spectrograms.

## Importing cluster data

In the import or ingestion stage, you will prepare a database containing data about the clusters you want to simulate as well as which pathways to simulate.

Typically, you will start with an XYZ file and run either ORCA or Gaussian to generate the quantum chemistry.

The exact ORCA and Gaussian settings to use depend upon the material of the clusters being studied and the desired level of accuracy versus available computation time and are beyond the scope of this guide.
Sometimes multiple analyses are run to estimate different properties of the cluster, for example one which is more accurate for energetics, and one which is more accurate for vibrational and rotational frequencies.
The following examples are given only as an indication of settings which have been used previously:

=== "ORCA"

    ```
    ! SARC-ZORA-TZVPP ZORA DLPNO-CCSD(T) Def2-TZVPP/C TightSCF TightPNO
    %pal nprocs 8
        end
    %Maxcore 15000.00
    %basis
            NewGTO C "ma-ZORA-def2-TZVPP" end
            NewGTO N "ma-ZORA-def2-TZVPP" end
            NewGTO S "ma-ZORA-def2-TZVPP" end
            NewGTO O "ma-ZORA-def2-TZVPP" end
            NewGTO H "ma-ZORA-def2-TZVPP" end
    NewGTO Cl "ma-ZORA-def2-TZVPP" end
    NewGTO Br "ma-ZORA-def2-TZVPP" end
    end
    * xyzfile -1 1 example.xyz
    ```

=== "Gaussian"

    ```
    # wb97xd 6-31++g** Opt=verytight int=ultrafine freq
    ```

Once you have run your analysis, you should have a directory with files named after the related cluster.
For example: [](){ #directory-listing-1 }

<figure markdown="span">
<div style="text-align: left;">
```
2A_2SA_negative.out
2A_1SA_neutral.out
1A_1SA_negative.out
1A_1SA_neutral.out
1A_2SA_negative.out
1SA_negative.out
1A_neutral.out
```
</div>

<figcaption> <em>Figure 1.</em> A directory listing containing only ORCA files</figcaption>
</figure>

It could also be, for example, that you have ORCA `.out` files, Gaussian `.log` files and XYZ `.xyz` like so: [](){ #directory-listing-2 }

<figure markdown="span">
<div style="text-align: left;">
```
2A_2SA_negative.out
2A_2SA_negative.log
2A_2SA_negative.xyz
2A_1SA_neutral.out
2A_1SA_neutral.log
2A_1SA_neutral.xyz
1A_1SA_negative.out
1A_1SA_negative.log
1A_1SA_negative.xyz
1A_1SA_neutral.out
1A_1SA_neutral.log
1A_1SA_neutral.xyz
1A_2SA_negative.out
1A_2SA_negative.log
1A_2SA_negative.xyz
1SA_negative.out
1SA_negative.log
1SA_negative.xyz
1A_neutral.out
1A_neutral.log
1A_neutral.xyz
```
</div>
<figcaption><em>Figure 2.</em> A directory listing containing XYZ, ORCA and Gaussian files</figcaption>
</figure>

You need to create two CSV files: one to contain information about the clusters, and one to contain information about the pathways.
In a moment, we'll talk about how to generate an initial version of these, so read this whole section before getting started.
First however, we'll look at what's in these files.

The clusters CSV relates the cluster name to its associated files.
One option if the files are named like [Figure 2][directory-listing-2] is to have a single column `name` for the cluster name, and another column `prefix` for the prefix of the file name to identify which files relate to which cluster like so:

```
name,prefix
2A_2SA_negative,2A_2SA_negative
2A_1SA_neutral,2A_1SA_neutral

...
```

Another option is to have one column per source file type, and have the file name in each column like so:

```
name,orca,gaussian
2_2SA_negative,orca1.out,gaussian1.log
2A_1SA_neutral,orca2.out,gaussian2.log

...
```

Next, specify the pathways to consider in the simulation in a pathways CSV file with `parent`, `product1` and `product2` columns like so:

```
parent,product1,product2
2A_2SA_negative,1A_1SA_negative,1A_1SA_neutral
2A_2SA_negative,1A_2SA_negative,1A_neutral
2A_2SA_negative,1SA_negative,2A_1SA_neutral
```

Rather than manually writing these files, you can use the [`apitofsim generate pathways`][apitofsim-generate-pathways] command to generate an initial version of these files based on the files in your directory.
With the `--guess-prefix` option, it will truncate the file extension, assuming your files are laid out as above.
The command needs only the information from an XYZ file, but can attempt to retrieve this from Gaussian or ORCA files using [ASE](https://ase-lib.org/).

So for example, if you have a directory like [Figure 2][directory-listing-2] you could run:

<code>
<a href="../cli/#apitofsim-generate-pathways">apitofsim generate pathways</a> --guess-prefix xyz pathways.csv clusters.csv *.xyz
</code>

And it would generate a `prefix`-based clusters CSV and a pathways CSV with all possible pathways based on the atom counts and charges of the clusters/molecules in the XYZ files.

Alternatively if you had a directory like [Figure 1][directory-listing-1] and wanted a non-prefix based `clusters.csv`, you could run:

<code>
<a href="../cli/#apitofsim-generate-pathways">apitofsim generate pathways</a> orca pathways.csv clusters.csv *.out
</code>

Nested directories are also supported, with the directory name being appended to the name of the cluster in order to prevent ambiguities.
This combines nicely with double star globbing `**` (to recursively traverse directory structures).
In Bash 4+ this can be enabled with `shopt -s globstar` (it is enabled by default in zsh).
For example:

<code>
<a href="../cli/#apitofsim-generate-pathways">apitofsim generate pathways</a> --guess-prefix orca pathways.csv clusters.csv **/*.out
</code>

The next stage is typically to inspect and modify the pathways CSV in case some pathways are not wanted.
This can be done with a text editor or with spreadsheet software such as Excel or LibreOffice Calc.

Once the CSV files are ready, you need to create a TOML configuration.
Assuming you continue working in the same directory, and that you are working with a directory like [Figure 2][directory-listing-2], and that you went with a prefix-based `clusters.csv`, your TOML configuration would start with something like this:

```toml
[[pathways]]
type = "csv"
pathways_path = "pathways.csv"
clusters_path = "clusters.csv"
```

This tells apitofsim you are using CSV ingestion and points to your pathways and clusters CSV files.

The next section tells which sources to use, how to find the filename from the prefix (if needed), and how to combine the data from different sources to get all the needed attributes of the clusters:

```toml
[pathways.clusters]
default_source = "gaussian"
electronic_energy = "orca.final_single_point_energy + gaussian.zero_point_energy"
```

The `default_source` is specified as `"gaussian"`, meaning that unless otherwise specified, the attributes of the clusters will be taken from the Gaussian files.
Each attribute from the following list of attributes can be specified either as a string specifying a single source to take the attribute from, or as an expression combining attributes from different sources:

 * `rotational_temperatures`
 * `vibrational_temperatures`
 * `electronic_energy`
 * `atomic_mass`
 * `charge`

Finally we specify which source to use as well as the suffix needed to get the full filename from each of the prefixes:

```toml
[pathways.clusters.sources.orca]
append_to_common_prefix = ".out"

[pathways.clusters.sources.gaussian]
append_to_common_prefix = ".log"
```

In case we were not using a prefix-based `clusters.csv`, we would instead specify the full filename in the `clusters.csv` and not need to specify the `append_to_common_prefix` for each source. However the sources still need to be specified like so:

```toml
[pathways.clusters.sources.orca]

[pathways.clusters.sources.gaussian]

```

Next are the parameters for running the simulation, the full description of which is given in [the reference documentation for the configuration file][configuration].
However, the example below should help with getting started:

```toml
[[configs]]
name = "myconfig"
alpha_factor = "0.25 halfturn"
T = "300.0 kelvin"
dc = "0.0005 meter"
radius_pinhole = "1 mm"
lengths = [ [ 0.001, 0.00244, 0.101, 0.00448, 0.0005 ], "meter" ]
pressures = [ [ 194.0, 3.88 ], "pascal"]
voltages = [ [ -19, -9, -7, -6, 11 ], "volt" ]

[configs.simulation]
N_iter = 1_000
M_iter = 1_000
tolerance = 1e-8
simulation_mode = "single-cluster"
sample_mode = "rejection"
use_old_dos_impl = false
k_total_mesh_mode = "compute_mesh_linear"
resolution = 1_000
N = 1_000
bin_width = "1.0 kelvin"
energy_max = "2.0e5 kelvin"
energy_max_rate = "1.0e5 kelvin"

[configs.gas]
radius = "1.84e-10 meter"
mass = "4.65e-26 kilogram"
adiabatic_index = 1.4

[configs.quadrupole]
dc_field = "0.0 volt"
ac_field = "200.0 volt"
radiofrequency = "1.3e6 Hz"
r_quadrupole = "6.0e-3 meter"
```

Once these are all prepared you can go ahead and create a database:

<code>
<a href="../cli/#apitofsim-db-prepare">apitofsim db prepare</a> create config.toml database.apitofsim
</code>

Foreign keys are omitted by default. Create with `--foreign-keys` to enable them;
primary keys and other constraints remain enabled in either case.
Run `apitofsim db check-integrity database.apitofsim` after ingestion or simulation and
before using reports to detect orphan rows.

### Cluster structure annotations 🤖

Install the `structures` extra to import annotations or generate them from geometry.
Use `apitofsim db prepare create --ase config.toml database.apitofsim` to retain
the cluster coordinates. Add the following table to the relevant CSV pathway dataset.

```toml
[pathways.clusters.structures]
annotations = "annotations.csv"
molecules = "molecules.csv"
include_well_known_molecules = true
infer_geometry = true
allow_proximity = false
variants = { label = "string", temperature_K = "number", measured = "boolean" }
```

| Configuration field | Default | Example | Meaning |
| --- | --- | --- | --- |
| `annotations` | Required in this table | `"annotations.csv"` | One row per cluster name. Paths in this table are relative to the cluster CSV. |
| `molecules` | Omitted | `"molecules.csv"` | Dataset-specific molecule catalogue. |
| `include_well_known_molecules` | `"auto"` | `true` | In auto mode, use the built-in catalogue if the dataset omits `molecules`. With `true`, load built-ins first, then replace whole rows by matching ID from the supplied CSV. With `false`, use only supplied rows. |
| `infer_geometry` | `false` | `true` | Identify covalent fragments and assign bond orders from the cluster coordinates. This makes geometry-based bonds available alongside any bonds from declared constituents. |
| `allow_proximity` | `false` | `true` | Allow hydrogens to be matched by proximity so that constituent bonds can be viewed on cluster coordinates after proton transfer. The heavy-atom skeletons must match. If the assignment is ambiguous, use molecule coordinates to view the constituent bonds. |
| `variants` | Empty table | `{ label = "string" }` | Give the name and type of each extra annotation column that describes a cluster variant. Supported types are `string`, `number` and `boolean`. |

#### Catalogue and annotation files

The packaged `well_known_molecules.csv` includes, for example:

```csv
id,common_name,formula,charge,smiles
acid,sulfuric acid,H2SO4,0,O=S(=O)(O)O
bisulfate,bisulfate,HSO4,-1,O=S(=O)([O-])O
water,water,H2O,0,O
```

A dataset can override the water reference and add sodium in `molecules.csv`:

```csv
id,common_name,formula,charge,smiles,xyz
water,water,H2O,0,O,water.xyz
sodium,sodium ion,Na,1,[Na+],
```

| Catalogue column | Example | Meaning |
| --- | --- | --- |
| `id` | `water` | Unique identifier used in composition expressions. Use letters, digits, underscores or hyphens. |
| `common_name` | `water` | Display name. |
| `formula` | `H2O` | ASE formula, including hydrogens. |
| `charge` | `0` | Integer net charge in elementary charge units. |
| `smiles` | `O` | Molecule graph including its protonation state. Leave the cell blank for a formula-only label. |
| `xyz` | `water.xyz` | Optional isolated reference for the coordinate matcher, relative to the catalogue CSV. Element counts must match the formula. |

Example `water.xyz` (ångströms):

```text
3
water
O 0.000 0.000 0.000
H 0.957 0.000 0.000
H -0.240 0.927 0.000
```

Example `annotations.csv` for two cluster rows:

```csv
name,composition,nominal_atom_map,label,temperature_K,measured
water_monomer,1*water,water-map.json,,298.15,true
hydrated_sodium,1*sodium+2*water,,isomer A,,false
```

| Annotation column | Example | Meaning |
| --- | --- | --- |
| `name` | `water_monomer` | Exact name in the cluster CSV. Provide each name once, including unresolved rows. |
| `composition` | `1*sodium+2*water` | Ordered positive integer counts and catalogue IDs. Totals must agree with the cluster charge and available atom counts. A blank cell leaves the nominal composition unresolved. |
| `nominal_atom_map` | `water-map.json` | Optional JSON file relative to the cluster CSV. Each entry gives the zero-based ASE index of the corresponding explicit-H nominal atom, in RDKit order for the declared composition. |
| Any declared variant | `label=isomer A`, `temperature_K=298.15`, `measured=true` | Use the configured column name. Blank cells omit the field. Numbers and booleans use JSON syntax. |

For a nominal O,H,H order and a cluster H,O,H order, `water-map.json` contains:

```json
[1, 0, 2]
```

#### Generating annotations

**From names.** Use this when the naming convention encodes the nominal
constituents. The runnable example parses the Besel counts and charge suffix
and writes one row per cluster:

```sh
python examples/besel2020/generate_annotations.py test/data/besel/clusters.csv annotations.csv
```

For another convention, implement a function returning a composition and any
variant fields. The helper accepts the input and output CSV paths on the command line. For names such as `3W_cold`:

```python
import re
from apitofsim.ingest.annotations import write_annotations_main

def describe(name):
    match = re.fullmatch(r"([1-9]\d*)W_(cold|warm)", name)
    if not match:
        raise ValueError(f"Unknown cluster name {name!r}")
    return {"composition": f"{match[1]}*water", "label": match[2]}

if __name__ == "__main__":
    write_annotations_main(describe, ["label"])
```

**From coordinates.** Select the zero-based CSV pathway dataset in the import
configuration. Its cluster CSV and source settings supply the coordinates and
net charge. The command can run before the annotations or pathways CSV exists.

```sh
apitofsim generate annotations config.toml suggested.csv --pathway-index 0
apitofsim generate annotations config.toml suggested.csv --molecules molecules.csv
```

| CLI input | Example | Meaning |
| --- | --- | --- |
| `config`, `output` | `config.toml suggested.csv` | Input configuration and output annotation CSV. |
| `--pathway-index` | `1` | Second entry in the pathways array. Defaults to zero. |
| `--max-ions` | `2` | Maximum number of charged constituent copies per cluster. Defaults to `1`. Use `0` for neutral constituents only or `2` to allow a pair of ions. |
| `--molecules` | `refs/molecules.csv` | Override the configured catalogue with a path relative to the working directory. |
| `--include-well-known-molecules` | `false` | Defaults to `false` for generation, independently of the import policy. Use `true` to include built-ins or `auto` to include them only when no catalogue CSV is supplied. |

For matching, supply a catalogue limited to the molecules expected in the experiment.
Including the well-known catalogue is discouraged because it increases the risk of false positives:
additional species can satisfy the same atom counts and charge and obtain a better geometry fit.

With standalone XYZ files, the first argument can instead be a cluster CSV.
Example `clusters.csv` for `apitofsim generate annotations clusters.csv suggested.csv --molecules molecules.csv`:

```csv
name,xyz,charge
water_monomer,water.xyz,0
```

| Standalone cluster column | Example | Meaning |
| --- | --- | --- |
| `name` | `water_monomer` | Unique name copied to the output CSV. |
| `xyz` | `water.xyz` | Cluster coordinates relative to this CSV. |
| `charge` | `0` | Integer net charge. |

A candidate composition must match the cluster’s element counts and net charge
and stay within the ion limit. Each charged molecule counts as one ion, including
a molecule with charge +2 or −2. If just one composition qualifies, the command
writes it immediately, even when its catalogue entries contain only formulas.

When several compositions qualify, the command compares their fit to the cluster
coordinates. Each reference molecule can rotate and translate independently.
The best fit has the smallest sum of squared distances (Å²) between matched
atoms of the same element, with every cluster atom used once. Supply an isolated
XYZ if you have a representative geometry, especially for a flexible molecule.
Otherwise the command generates one reference geometry from its SMILES.
Fitting can take time for large clusters with many repeated elements.

Review the suggestions before using the file as `annotations`. The command
leaves the composition blank and prints a diagnostic if no candidate qualifies,
if candidates tie within 1e-8 Å², or if a reference geometry is missing for a
comparison. For the Besel cluster `1A_1SA_neutral`, the default ion limit admits
sulfuric acid and ammonia. With the built-in catalogue and `--max-ions 2`,
the coordinate fit prefers bisulfate and ammonium. Both compositions satisfy
the elemental formula and net charge.

## Running the simulation

Depending on your parameters and the number of pathways, the simulation can take from minutes to hours to run.
The simulation scales well with the number of CPU cores, so you can expect a significant speedup by running on a large node within a computing cluster.
Everything needed is contained in the database, so if you decide to do this, it's simply a matter of installing `apitofsim` on the cluster and then copying over the database file.

Then you are ready to run:

<code>
<a href="../cli/#apitofsim-db-run">apitofsim db run</a> database.apitofsim
</code>

## Analysing the results

All results are stored in the database.

A convenient way of inspecting your result database is to use [apitofsim-resultviewer](https://github.com/VilmaLab/apitofsim-resultviewer). This package offers functionality above and beyond that accessible from the command line tools. The rest of this document details working with the command line tools.

Cluster and pathway reports include Unicode structure names such as
`H₂SO₄·(NH₃)₂` alongside the original cluster names. The names use the stored
constituent bonds. A cluster with no constituent structure has a NULL name,
even when a geometry-based structure is available. The column prefix identifies
the cluster’s role, for example `cluster_structure_name` or `product1_structure_name`.
In a tree experiment, `cluster_structure_name` identifies the root and
`pathway_cluster_structure_name` identifies the parent of the reported pathway.

To compare both bond assignments for a cluster, query the database directly:

```sql
select basis, structure_name
from cluster_structure_names
where cluster_id = 1;
```

If a database already contains structure data, update its stored report views
with `apitofsim db refresh-views database.apitofsim`.

You can generate CSV reports from the database file, e.g. for usage in Excel or LibreOffice Calc, with the `apitofsim db report` command, for example:

<code>
<a href="../cli/#apitofsim-db-report">apitofsim db report</a> pathway-report database.apitofsim pathway_report.csv
</code>

<code>
<a href="../cli/#apitofsim-db-report">apitofsim db report</a> experiment-report database.apitofsim experiment_report.csv
</code>

<code>
<a href="../cli/#apitofsim-db-report">apitofsim db report</a> experiment-summary database.apitofsim experiment_summary.csv
</code>

You can also generate plots directly from the database file.

As a summary, you can plot a bar chart of the survival probability of each cluster:

<code>
<a href="../cli/#apitofsim-db-plot-survival">apitofsim db plot survival</a> database.apitofsim survival.png
</code>

You can also generate spectrograms.
For example:

<code>
<a href="../cli/#apitofsim-db-plot-spectrogram-many">apitofsim db plot spectrogram-many</a> database.apitofsim spectrograms
</code>

This will create a directory called `spectrograms` containing a spectrogram for each cluster.

Survival bars use common names by default. Spectrogram peaks are unlabelled by
default and use common names when labels are enabled. Add `--structure-names`
to display constituent formulas where available. Clusters without a constituent
structure keep their common name. For example:

```sh
apitofsim db plot survival database.apitofsim survival.png --structure-names
apitofsim db plot spectrogram-many database.apitofsim spectrograms --label nonzero --structure-names
```

The same peak-label options apply to `spectrogram`. Filename generation and parent filters
use common names in either mode. In Python, call
`plot_survival(db, run_id, structure_names=True)` from `apitofsim.plotting.survivals`.
For a spectrogram, pass `structure_names=True` to `get_intensities` and give its
result to `plot_spectrogram` with the desired `label` mode. To look up the cluster
behind each peak, pass `include_product_id=True` to `get_intensities` and join
the returned `product_id` column to `cluster.id`. This works with either label
mode. For a surviving parent, `product_id` equals `parent_id`.

Note that the fragmentation simulation does not take into account transmission efficiency.
There are some rudimentary models available which can be applied in order to attempt to model transmission based on mass.
These are based on simple curve fitting of experimental data.
They correspond to particular instrument settings, and are expected to be even less accurate when used for other settings.

| Name          | Charge   | Voltages (V) |
| ------------- | ---------|--------------|
| `old`         | negative | $[-19, -9, -7, -6, 11]$ |
| `new_neg`     | negative | $[-19, -9, -7, -6, 11]$ |
| `new_pos`     | positive | $[25, 12, -4, -8, -17]$ |

You can use these models for plotting spectrograms like so:

<code>
<a href="../cli/#apitofsim-db-plot-spectrogram-many">apitofsim db plot spectrogram-many</a> --model-transmission=new_neg database.apitofsim spectrograms
</code>
