"""Build and inspect configured ZEN-europe parameters.

Model membership, settings and build selection live in CONFIG_PATH.
The optional inspection block is consumed here, not passed to ZEN-creator.
Run in a fresh kernel after changing the config: dataset instances can
retain state between runs. Built data stay available in model and results.
"""
from pathlib import Path
import os
import numpy as np
import pandas as pd
import geopandas as gpd
import yaml

# Paths below are relative to the repository root.
CONFIG_PATH = "tests/configs/model_parameters_config.yaml"

# Display and export controls. No files are exported with these defaults.
SHOW_PLOTS = True
SHOW_HISTOGRAMS = True
SHOW_MAPS = True
PRINT_SUMMARY = True
PRINT_TABLES = False
PRINT_EFFECTIVE_SETTINGS = False
PRINT_DEFAULT_SETTINGS = False
PLOT_YEAR = 2025
# Optional slices: {"element.parameter": {"index_level": value}}
PLOT_SELECTIONS = {}
MERGE_EQUAL_REVERSE_EDGES = False
MAX_MAP_EDGES = None       # Set to None to allow maps of any size.
EXPORT = "none"          # "none", "selected", or "model" (requires build: all).
SAVE_PLOTS = False
OUTPUT_DIRECTORY = "data/created_models/parameter_inspection"


def repository_root():
    for folder in Path(__file__).resolve().parents:
        if (folder / "zen_europe").is_dir():
            return folder
    raise FileNotFoundError("Place this script inside the ZEN-europe repository.")


def finish_figure(fig, output, name):
    import matplotlib.pyplot as plt
    fig.tight_layout()
    if SAVE_PLOTS:
        output.mkdir(parents=True, exist_ok=True)
        fig.savefig(output / f"{name}.png", dpi=150)
    if not SHOW_PLOTS:
        plt.close(fig)


def spatial_series(frame, default, element, model, year, selections):
    """Select one numeric spatial vector; fill sparse rows with its default."""
    import pandas as pd
    data = None if frame is None else frame.copy()
    if data is not None:
        for level, value in selections.items():
            if level not in data.index.names:
                raise ValueError(f'Plot selection level {level!r} is absent.')
            data = data.xs(value, level=level) if data.index.nlevels > 1 else data.loc[[value]]
        for level in ('year_construction', 'year'):
            if level in data.index.names:
                years = data.index.get_level_values(level).unique()
                if year in years:
                    data = data.xs(year, level=level) if data.index.nlevels > 1 else data.loc[[year]]
                elif len(years) == 1 and data.index.nlevels > 1:
                    data = data.droplevel(level)
                else:
                    return None, 'No unique spatial slice for the requested plot year.'
        if data.index.nlevels > 1 or not data.index.is_unique:
            return None, 'Additional index selections are needed for a spatial plot.'
        numeric = data.select_dtypes(include='number')
        column = year if year in numeric.columns else str(year)
        if column in numeric.columns:
            values = numeric[column]
        elif numeric.shape[1] == 1:
            values = numeric.iloc[:, 0]
        else:
            return None, 'A unique numeric column could not be selected for a spatial plot.'
    else:
        values = pd.Series(dtype=float)
    if frame is None:
        if isinstance(default, (int, float)) and not isinstance(default, bool):
            values = pd.Series([default], index=["default"], dtype=float)
            values.attrs["spatial_domain"] = "scalar"
            return values, None
        return None, "No numeric parameter values or scalar default."
    labels = set(values.index)
    node_ids = pd.Index(model.spatial_representation.node_ids)
    edge_ids = model.energy_system.set_edges.df.index
    if labels and labels <= set(edge_ids):
        domain, kind = edge_ids, "edges"
    elif labels and labels <= set(node_ids):
        domain, kind = node_ids, "nodes"
    else:
        return None, "Values are not indexed by model nodes or edges; no spatial map."
    values = values.reindex(domain)
    if isinstance(default, (int, float)) and not isinstance(default, bool):
        values = values.fillna(default)
    values.attrs["spatial_domain"] = kind
    return values, None


def plot_values(values, element, parameter, model, output, unit, max_edges):
    import numpy as np
    import matplotlib.pyplot as plt
    from matplotlib.colors import Normalize
    from matplotlib.cm import ScalarMappable
    from matplotlib.patches import FancyArrowPatch

    finite = values[np.isfinite(values)]
    if finite.empty:
        return 'No finite values for plotting.'
    if SHOW_HISTOGRAMS:
        fig, ax = plt.subplots(figsize=(7, 4))
        ax.hist(finite.to_numpy(), bins=min(30, max(1, len(finite))), edgecolor='white')
        ax.set(xlabel=f'{parameter} [{unit}]' if unit else parameter, ylabel='Count', title=element.name)
        finish_figure(fig, output, f'{parameter}_histogram')
    if not SHOW_MAPS or values.attrs.get('spatial_domain') == 'scalar':
        return 'Scalar default: histogram shown; no spatial map.'
    regions = model.spatial_representation.geometries.to_crs('EPSG:3035')
    fig, ax = plt.subplots(figsize=(9, 8))
    if values.attrs.get('spatial_domain') == 'edges':
        edges = model.energy_system.set_edges.df.reindex(finite.index)
        if max_edges is not None and len(edges) > max_edges:
            plt.close(fig)
            return f'Histogram shown; map omitted because {len(edges)} edges exceed max_map_edges.'
        regions.boundary.plot(ax=ax, color='0.65', linewidth=.4)
        coordinates = model.energy_system.set_nodes.df
        points = gpd.GeoSeries(
            gpd.points_from_xy(coordinates["lon"], coordinates["lat"]),
            index=coordinates.index, crs="EPSG:4326",
        ).to_crs(regions.crs)
        lo, hi = float(finite.min()), float(finite.max())
        norm = Normalize(lo, hi if hi > lo else lo + max(abs(lo)*.01, 1e-9))
        cmap = plt.get_cmap('viridis')
        # Look up reverse connections only when the option is enabled.
        directions = {}
        if MERGE_EQUAL_REVERSE_EDGES:
            for edge, row in edges.iterrows():
                pair = (row.node_from, row.node_to)
                directions.setdefault(pair, []).append(edge)

        drawn = set()

        for edge, row in edges.iterrows():
            if edge in drawn:
                continue

            left, right = row.node_from, row.node_to
            value = finite.loc[edge]
            merge = False

            if MERGE_EQUAL_REVERSE_EDGES and left != right:
                forward = directions.get((left, right), [])
                reverse = directions.get((right, left), [])

                # Merge only an unambiguous pair with exactly equal values.
                if len(forward) == 1 and len(reverse) == 1:
                    reverse_edge = reverse[0]
                    merge = value == finite.loc[reverse_edge]
                    if merge:
                        drawn.add(reverse_edge)

            a, b = points.loc[left], points.loc[right]
            colour = cmap(norm(value))

            if merge:
                ax.plot(
                    [a.x, b.x], [a.y, b.y],
                    color=colour, linewidth=1, alpha=.85,
                )
            else:
                ax.add_patch(FancyArrowPatch(
                    (a.x, a.y), (b.x, b.y),
                    connectionstyle="arc3,rad=0.10",
                    arrowstyle="-|>", mutation_scale=6,
                    linewidth=1, color=colour, alpha=.85,
                ))

            drawn.add(edge)
        fig.colorbar(ScalarMappable(norm=norm, cmap=cmap), ax=ax, label=unit or parameter, shrink=.65)
        ax.set_title(f"{element.name}: {parameter}")
    else:
        regions.assign(value=values.reindex(regions.index)).plot(
            column='value', ax=ax, legend=True, cmap='viridis', edgecolor='0.5', linewidth=.3,
            missing_kwds={'color': 'lightgrey'},
        )
        ax.set_title(f'{element.name}: {parameter} [{unit}]')
    ax.set_axis_off()
    finish_figure(fig, output, f'{parameter}_map')
    return 'Histogram and map prepared; plot values retain the source attribute unit.'



def run():
    """Return the model, inspected attributes and summary without exporting by default."""
    # Import the normal entrypoint to register settings and element classes.
    import zen_europe.model_creator
    from zen_creator import Model
    from zen_creator.utils.config import Config
    from zen_creator.utils.config.config import _reject_controlled_paths
    from zen_creator.utils.settings import Settings
    from zen_creator.utils.attribute import Attribute
    from zen_europe.settings.cache import set_active_cache_settings
    from zen_europe.global_scenarios import define_global_scenarios

    root = repository_root()
    os.chdir(root)  # Match the normal command-line working directory.
    config_path = (root / CONFIG_PATH).resolve()
    document = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
    selection = document.pop("inspection", {})
    mode = selection.get("build", "all")
    if mode not in {"all", "elements", "parameters", "initialize"}:
        raise ValueError("inspection.build must be all, elements, parameters or initialize.")
    if EXPORT not in {"none", "selected", "model"}:
        raise ValueError("EXPORT must be none, selected or model.")
    if EXPORT == "model" and mode != "all":
        raise ValueError("A complete model export requires inspection.build: all.")

    settings = Settings.load_from_yaml(config_path)
    document.pop("settings", None)
    # Apply the same controlled-path and configuration validation as the loader.
    _reject_controlled_paths(document)
    config = Config.model_validate(document)
    config._loaded_from = config_path
    model = Model.from_config(config, settings=settings)
    set_active_cache_settings(model.settings.cache)
    model.name = config_path.stem
    output = (root / OUTPUT_DIRECTORY).resolve()
    model.output_folder = output
    if PRINT_EFFECTIVE_SETTINGS:
        print("Effective settings:\n" + yaml.safe_dump(settings.model_dump(mode="json")))
    if PRINT_DEFAULT_SETTINGS:
        print("Default settings:\n" + yaml.safe_dump(Settings().model_dump(mode="json")))

    available = {"energy_system": model.energy_system, **model.elements}
    if mode == "all":
        # Normal full-build workflow, including global scenarios, before writing.
        model.build()
        model.apply_global_scenarios(define_global_scenarios)
        requests = {name: list(element.attributes) for name, element in available.items()}
    elif mode == "elements":
        names = selection.get("elements", [])
        if not names:
            raise ValueError("List at least one inspection.elements entry.")
        requests = {}
        for name in names:
            if name not in available:
                raise ValueError(f"Element {name!r} is absent from the configured model.")
            available[name].build()
            requests[name] = list(available[name].attributes)
    elif mode == "parameters":
        requests = selection.get("parameters", {})
        if not requests:
            raise ValueError("Supply inspection.parameters as element: [parameter, ...].")
    else:
        requests = {}

    results, records = {}, []
    for element_name, names in requests.items():
        if element_name not in available:
            raise ValueError(f"Element {element_name!r} is absent from the configured model.")
        element = available[element_name]
        for name in names:
            attribute = getattr(element, name)
            if not isinstance(attribute, Attribute):
                raise TypeError(f"{element_name}.{name} is not a model attribute.")
            frame = attribute.df  # Normal lazy parameter build, with dependencies.
            # Use a consistent table format for summaries and plotting.
            if isinstance(frame, pd.Series):
                frame = frame.to_frame()
            key = f"{element_name}.{name}"
            results[key] = attribute
            numeric = pd.DataFrame() if frame is None else frame.select_dtypes(include="number")
            array = numeric.to_numpy(dtype=float).ravel()
            finite = array[np.isfinite(array)]
            records.append(dict(parameter=key, rows=0 if frame is None else len(frame),
                                unit=str(attribute.unit or ""), default=attribute.default_value,
                                minimum=finite.min() if len(finite) else None,
                                maximum=finite.max() if len(finite) else None,
                                missing=int(np.isnan(array).sum()),
                                infinite=int(np.isinf(array).sum())))
            folder = output / element.relative_output_path
            if EXPORT == "selected":
                folder.mkdir(parents=True, exist_ok=True)
                attribute.save_data(str(folder), element.name)
                (folder / f"{name}_sources.md").write_text(attribute.sources_to_str(), encoding="utf-8")
            if PRINT_TABLES:
                print(f"\n{key} [{attribute.unit}]; default={attribute.default_value}\n{frame}")
            if (SHOW_PLOTS or SAVE_PLOTS) and (SHOW_HISTOGRAMS or SHOW_MAPS):
                values, reason = spatial_series(frame, attribute.default_value, element, model,
                                                PLOT_YEAR, PLOT_SELECTIONS.get(key, {}))
                if reason:
                    # Non-spatial numeric tables can still have a useful histogram.
                    if SHOW_HISTOGRAMS and len(finite):
                        import matplotlib.pyplot as plt
                        fig, ax = plt.subplots(figsize=(7, 4))
                        ax.hist(finite, bins=min(30, len(finite)))
                        ax.set(title=key, xlabel=str(attribute.unit or "value"), ylabel="Count")
                        finish_figure(fig, folder, f"{name}_histogram")
                    print(f"{key}: {reason}")
                else:
                    plot_values(values, element, name, model, folder,
                                str(attribute.unit or ""), MAX_MAP_EDGES)
    summary = pd.DataFrame(records)
    if PRINT_SUMMARY and not summary.empty:
        print(summary.to_string(index=False))
    if EXPORT == "model":
        model.write()
        print(f"Model exported to {model.output_path}")
    elif EXPORT == "selected":
        print(f"Selected attributes exported to {output}")
    if SHOW_PLOTS:
        import matplotlib.pyplot as plt
        plt.show()
    return model, results, summary


if __name__ == "__main__":
    model, results, summary = run()
