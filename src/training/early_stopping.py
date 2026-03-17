"""Early stopping callback for training."""


class EarlyStopping:
    """Stop training when a monitored metric stops improving.

    Tracks validation AUC (or any metric where higher is better) and
    triggers a stop after `patience` epochs without improvement exceeding
    `min_delta`.
    """

    def __init__(
        self,
        patience: int = 3,
        min_delta: float = 0.0001,
        mode: str = "max",
    ):
        """
        Args:
            patience: number of epochs to wait after last improvement.
            min_delta: minimum change to qualify as an improvement.
            mode: 'max' if higher metric is better (e.g. AUC),
                  'min' if lower metric is better (e.g. loss).
        """
        self.patience = patience
        self.min_delta = min_delta
        self.mode = mode
        self.counter = 0
        self.best_value: float | None = None
        self.should_stop = False

    def __call__(self, value: float) -> bool:
        """Check if training should stop.

        Args:
            value: current metric value.

        Returns:
            True if training should stop.
        """
        if self.best_value is None:
            self.best_value = value
            return False

        if self.mode == "max":
            improved = value > self.best_value + self.min_delta
        else:
            improved = value < self.best_value - self.min_delta

        if improved:
            self.best_value = value
            self.counter = 0
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.should_stop = True
                return True

        return False

    def reset(self) -> None:
        self.counter = 0
        self.best_value = None
        self.should_stop = False
