"""Predict relative build performance for a new application on a new platform."""

from .load import HW, columns, strip
from .transfer import CrossApplicationModel, platform_history


def nothing_fixed_history(table, application, platform, *, pretrain_on=None):
    """Hold out every run of the target application and every run on the target machine (any platform
    with the target's CPU, e.g. the CPU-only runs of a "<CPU> + CUDA device" target)."""
    return platform_history(table[table.application != application], platform, pretrain_on=pretrain_on,
                            hold_out_machine=True)


class NothingFixedModel(CrossApplicationModel):
    """Wrap a caller-chosen estimator with shared flags and target context.

    Supply the target's properties as a raw app_features mapping, or as JSON
    in the properties folder. predict_performance takes the hardware features
    and candidate builds, as it does for the existing transfer models.
    """

    def __init__(self, model_type, application, platform, properties=None, *, app_features=None):
        super().__init__(model_type, application, properties, app_features=app_features)
        self.platform = platform

    def fit(self, table):
        train = nothing_fixed_history(table, self.application, self.platform)
        if train.empty:
            raise ValueError(f"{self.application} / {self.platform}: "
                             "no runs from other applications on other platforms")
        return super().fit(train)

    def training_table(self, table):
        prepared = super().training_table(table)
        context = prepared[columns(prepared, HW)]
        self.context_defaults = {strip(name): "unknown" for name in context}
        numeric_defaults = context.select_dtypes(include="number").median().fillna(0)
        self.context_defaults.update({strip(name): value for name, value in numeric_defaults.items()})
        return prepared

    def predict_performance(self, hardware, builds):
        return super().predict_performance({**self.context_defaults, **hardware}, builds)
