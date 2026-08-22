class ConfigError(Exception):
    """Raised at startup when the configuration is not internally consistent.

    Deliberately fatal. A silently-defaulted hazard rate or gate threshold
    would corrupt every number the engine reports, so it is better to refuse
    to start than to run on a guess.
    """


class ExecutionError(Exception):
    """Raised when an action could not be dispatched to its port."""
