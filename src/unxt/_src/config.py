"""Configuration for unxt using traitlets.

TOML configuration is discovered automatically from ``pyproject.toml`` at import
time.
"""

__all__ = (
    "AbstractUnxtConfig",
    "QuantityReprConfig",
    "QuantityStrConfig",
    "RuntimeChecksConfig",
    "UnxtConfig",
    "config",
)

import contextlib
import functools as ft
import threading
import tomllib
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from types import TracebackType
from typing import Any, ClassVar, Final

import jax
from traitlets import Bool, Enum, TraitError, Union, default, observe
from traitlets.config import Config, Configurable, SingletonConfigurable
from traitlets.traitlets import Int


@ft.cache
def _override_keys(cls: type, /) -> frozenset[str]:
    """Trait names on ``cls`` eligible for thread-local override.

    Derived from the traits themselves rather than hand-listed, so the two
    cannot drift apart when a trait is added or renamed. Cached per class:
    ``class_traits`` walks the MRO, and this is consulted on every attribute
    read that happens while an override is active.
    """
    return frozenset(cls.class_traits(config=True))  # type: ignore[attr-defined]


class LocalConfigurable(Configurable):
    """Base class for config objects that support thread-local overrides.

    This class provides a mechanism for temporary, thread-local configuration
    changes that can be used in nested contexts (e.g., within a quantity's
    ``__repr__()``). Concrete subclasses only declare their traits; the
    override lookup and the ``override()`` context manager live here.
    """

    # Thread-local storage for context manager overrides
    _local: threading.local

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        # Per-instance override stack. This MUST NOT be a class attribute:
        # sharing one ``threading.local`` across instances lets ``override()``
        # on any instance (e.g. a throwaway ``QuantityReprConfig()``) leak into
        # every other instance, including the global ``unxt.config`` singleton.
        object.__setattr__(self, "_local", threading.local())

    def __getattribute__(self, name: str) -> Any:
        """Get attribute, checking thread-local overrides first.

        This runs on *every* attribute access, so the stack is read first:
        with no override active that is a single dict lookup.
        """
        obj_getattr = object.__getattribute__
        # ``_local`` is only set once ``__init__`` runs, and traitlets touches
        # attributes ~40 times before that; read it out of the instance dict so
        # those are a dict miss rather than a raised-and-caught AttributeError.
        local = obj_getattr(self, "__dict__").get("_local")
        stack = vars(local).get("stack") if local is not None else None

        if stack and name in _override_keys(type(self)):
            # Return the most recent override for this attribute
            for overrides in reversed(stack):
                if name in overrides:
                    return overrides[name]

        return obj_getattr(self, name)

    def _on_override(self) -> None:
        """React to an override that starts or ends; does nothing by default."""

    def override(
        self, cfg: Config | None = None, /, **kwargs: Any
    ) -> "_NestedConfigContext":
        """Create a context manager for temporary config changes.

        Parameters
        ----------
        cfg : traitlets.config.Config, optional
            A traitlets Config object with settings for this config class.
            Cannot be used together with keyword arguments.
        **kwargs
            Configuration options to set temporarily (e.g.,
            short_arrays="compact").  Cannot be used together with cfg
            parameter.

        Returns
        -------
        _NestedConfigContext
            A context manager that applies the config changes on entry
            and restores previous values on exit.

        Raises
        ------
        ValueError
            If both cfg and keyword arguments are provided.

        Examples
        --------
        Using keyword arguments:

        >>> import unxt as u
        >>> with u.config.quantity_repr.override(
        ...     short_arrays="compact", use_short_name=True
        ... ):
        ...     q = u.Q([1, 2, 3], "m")
        ...     print(repr(q))
        Q([1, 2, 3], unit='m')

        Using a Config object:

        >>> from traitlets.config import Config
        >>> cfg = Config()
        >>> cfg.QuantityReprConfig.short_arrays = "compact"
        >>> cfg.QuantityReprConfig.use_short_name = True
        >>> with u.config.quantity_repr.override(cfg):
        ...     q = u.Q([1, 2, 3], "m")
        ...     print(repr(q))
        Q([1, 2, 3], unit='m')

        >>> print(str(q))
        Quantity([1, 2, 3], unit='m')

        """
        keys = _override_keys(type(self))
        cls_name = type(self).__name__

        if cfg is not None and kwargs:
            msg = "Cannot specify both cfg and keyword arguments to override()"
            raise ValueError(msg)

        if kwargs:
            unknown_keys = set(kwargs) - keys
            if unknown_keys:
                valid_keys = ", ".join(sorted(keys))
                unknown = ", ".join(sorted(unknown_keys))
                msg = (
                    f"Unknown {cls_name} override option(s): {unknown}. "
                    f"Valid options are: {valid_keys}"
                )
                raise ValueError(msg)

            # Validate and resolve values through traitlets immediately so
            # override() fails fast with clear errors.
            temp_instance = self.__class__()
            validated_kwargs: dict[str, Any] = {}
            for key, value in kwargs.items():
                try:
                    setattr(temp_instance, key, value)
                except TraitError as e:
                    msg = (
                        f"Invalid value for {cls_name} override option "
                        f"'{key}': {value!r}"
                    )
                    raise ValueError(msg) from e
                # Bypass thread-local override lookup when reading back the
                # resolved trait value from the temporary instance.
                validated_kwargs[key] = object.__getattribute__(temp_instance, key)
            kwargs = validated_kwargs

        if cfg is not None:
            # Create a temporary instance, apply the config to it, and read the
            # resolved trait values. This ensures LazyConfigValue objects are
            # properly resolved to their actual values.
            temp_instance = self.__class__(config=cfg)
            # Only override the traits the Config actually specifies. Iterating
            # every trait would read the class default for traits absent from
            # ``cfg`` and clobber any globally-configured value on entry.
            specified: set[str] = set()
            for klass in type(self).__mro__:
                section = cfg.get(klass.__name__, None)
                if section:
                    specified |= set(section)
            # Intersect with the *override allowlist*, not all traits:
            # ``__getattribute__`` only consults these keys, so an entry outside
            # it could never be observed -- it would just be a dead push.
            overrides = {
                name: object.__getattribute__(temp_instance, name)
                for name in specified & keys
            }
            kwargs = overrides

        return _NestedConfigContext(self, kwargs)


@dataclass(frozen=True, slots=True)
class _NestedConfigContext:
    """Context manager for temporary config changes on nested config objects.

    This class should not be instantiated directly. Use the override() method
    on nested config objects (e.g., config.quantity_repr.override(...)).
    """

    config: LocalConfigurable  # The nested config object (e.g., QuantityReprConfig)
    overrides: dict[str, Any]  # {attr: value}

    def __enter__(self) -> LocalConfigurable:
        """Enter context, pushing overrides onto thread-local stack."""
        # Initialize thread-local stack if needed
        if not hasattr(self.config._local, "stack"):  # noqa: SLF001
            self.config._local.stack = []  # noqa: SLF001

        # Push overrides onto the stack
        self.config._local.stack.append(self.overrides)  # noqa: SLF001
        self.config._on_override()  # noqa: SLF001
        return self.config

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        """Exit context, popping overrides from thread-local stack."""
        # Pop overrides from the stack
        if hasattr(self.config._local, "stack") and self.config._local.stack:  # noqa: SLF001
            self.config._local.stack.pop()  # noqa: SLF001
            self.config._on_override()  # noqa: SLF001


# ============================================================================
# Quantity display


class AbstractQuantityDisplayConfig(LocalConfigurable):
    """Display options shared by the quantity ``repr()`` / ``str()`` configs.

    Concrete subclasses set the ``short_arrays`` default -- ``False`` for
    ``repr()`` (faithful, round-trippable) and ``"compact"`` for ``str()``
    (readable) -- and are distinct classes so a `traitlets.config.Config` can
    address them separately by name.
    """

    short_arrays: ClassVar[object] = Union(
        [Bool(), Enum(("compact",))],
        default_value=False,
        help=(
            "Controls array display. "
            "Options: 'compact' (values only), "
            "True (shape/dtype), False (full array representation)"
        ),
    ).tag(config=True)

    use_short_name: ClassVar[object] = Bool(
        default_value=False,
        help=(
            "Use a class's short name if available (e.g. Quantity -> Q, "
            "ParametricQuantity -> PQ)"
        ),
    ).tag(config=True)

    named_unit: ClassVar[object] = Bool(
        default_value=True,
        help="Display unit as named argument (unit='m') vs positional ('m')",
    ).tag(config=True)

    indent: ClassVar[object] = Int(
        default_value=4, help="Indentation level for nested structures"
    ).tag(config=True)


class QuantityReprConfig(AbstractQuantityDisplayConfig):
    """Configuration for quantity ``__repr__()`` display options.

    This controls how quantity objects are displayed in ``repr()``. It is
    consumed by ``AbstractQuantity.__repr__`` and so applies to every quantity
    class, including the default ``Quantity`` (and ``ParametricQuantity`` from
    the ``unxts.parametric`` package).

    Attributes
    ----------
    short_arrays : bool | Literal["compact"]
        Controls how arrays are displayed in repr. Options:

        - "compact": Show array values without Array wrapper
        - `True`: Show short array summary (shape/dtype)
        - `False`: Show full array representation

        Default: `False`
    use_short_name : bool
        If True and a class has a `short_name` attribute, use the short
        name instead of the full class name in repr. Default: False
    named_unit : bool
        If `True`, display unit as a named argument `unit='m'`.
        If `False`, display unit as a positional argument `'m'`.
        Default: `True`
    indent : int
        Indentation width for nested structures in repr. Default: 4

    Examples
    --------
    >>> import unxt as u
    >>> with u.config.quantity_repr.override(
    ...     short_arrays="compact", use_short_name=True
    ... ):
    ...     q = u.Q([1, 2, 3], "m")
    ...     print(repr(q))
    Q([1, 2, 3], unit='m')

    """


class QuantityStrConfig(AbstractQuantityDisplayConfig):
    """Configuration for quantity ``__str__()`` display options.

    This controls how quantity objects are displayed in ``str()``. It is
    consumed by ``AbstractQuantity.__str__`` and so applies to every quantity
    class, including the default ``Quantity`` (and ``ParametricQuantity`` from
    the ``unxts.parametric`` package).

    Attributes
    ----------
    short_arrays : bool | Literal["compact"]
        Controls how arrays are displayed in str. Options:

        - "compact": Show array values without Array wrapper
        - `True`: Show short array summary (shape/dtype)
        - `False`: Show full array representation

        Default: "compact"
    use_short_name : bool
        If True and a class has a `short_name` attribute, use the short
        name instead of the full class name in str. Default: False
    named_unit : bool
        If True, display unit as a named argument `unit='m'`.
        If False, display unit as a positional argument `'m'`.
        Default: True
    indent : int
        Indentation width for nested structures in str representation.
        Default: 4

    Examples
    --------
    >>> import unxt as u
    >>> with u.config.quantity_str.override(short_arrays=True, use_short_name=True):
    ...     q = u.Q([1, 2, 3], "m")
    ...     print(str(q))
    Q(i32[3], unit='m')

    >>> print(str(q))
    Quantity([1, 2, 3], unit='m')

    """

    @default("short_arrays")
    def _short_arrays_default(self) -> str:
        """``str()`` favours readability, so arrays print as bare values."""
        return "compact"


# ============================================================================
# Run-time checks


class RuntimeChecksConfig(LocalConfigurable):
    """What to do if a value fails a check that must wait until run time.

    Under `jax.jit` the value of an argument is not known, so for example
    ``u.Q(x, "m") > y``, which needs a ``y`` of 0 or infinity, is checked when the
    compiled function runs.

    Attributes
    ----------
    on_error : Literal["raise", "nan"]
        - "raise": Raise an error. JAX needs a host callback for this, and
          `jax.export` cannot export a function with one.
        - "nan": Continue with NaN, which `jax.export` can export. A comparison
          with NaN is `False`, except ``!=``.

        Default: "raise"

    Notes
    -----
    The check is part of the compiled function. So that no function keeps the
    check of the other mode, a change of ``on_error`` clears JAX's caches, and JAX
    compiles each function again. The caches are shared by all threads, so do not
    change ``on_error`` while another thread compiles.

    Examples
    --------
    >>> import jax
    >>> import jax.numpy as jnp
    >>> import unxt as u
    >>> with u.config.runtime_checks.override(on_error="nan"):
    ...     jax.jit(lambda x, y: x > y)(u.Q(1.0, "m"), jnp.array([0.0, 0.5]))
    Quantity(Array([False, False], dtype=bool), unit='')

    """

    on_error: ClassVar[object] = Enum(
        ("raise", "nan"),
        default_value="raise",
        help="Raise an error, or continue with NaN so `jax.export` works",
    ).tag(config=True)

    _compiled_with: str = "raise"

    @observe("on_error")
    def _on_override(self, _: Any = None) -> None:
        """Clear JAX's caches if the mode is not the one they were made with."""
        if self.on_error != self._compiled_with:
            self._compiled_with = self.on_error
            jax.clear_caches()


# ============================================================================
# Unxt configuration


class AbstractUnxtConfig:
    """Mixin for hierarchical, unxt-style config singletons.

    A concrete config inherits this alongside
    :class:`~traitlets.config.SingletonConfigurable`, declares the sections it
    accepts via ``_override_sections``, and creates its nested config objects
    in ``__init__``. This mixin
    provides the shared top-level ``override()`` context manager, so packages
    that mirror this config (e.g. ``unxts.parametric``) can reuse the same
    machinery -- their singletons are accepted by :class:`_ConfigContext`
    without reimplementation.

    It is a plain mixin (not itself a ``SingletonConfigurable``) so that each
    concrete config keeps its own independent singleton instance.
    """

    # Names of the nested config sections; set by subclasses. The valid option
    # names come from each section's own traits (see ``_override_keys``).
    _override_sections: ClassVar[tuple[str, ...]] = ()

    def override(self, **kwargs: Any) -> "_ConfigContext":
        """Create a context manager for temporary config changes.

        Use double-underscore notation for nested configs, e.g.
        ``quantity_repr__short_arrays="compact"``.

        Raises
        ------
        ValueError
            If an unknown configuration option is provided.

        """
        # Parse nested config overrides (e.g., quantity_repr__short_arrays)
        parsed_overrides: dict[str, dict[str, Any]] = {}
        for key, value in kwargs.items():
            if "__" in key:
                config_name, attr_name = key.split("__", 1)
                if config_name not in self._override_sections:
                    valid_configs = ", ".join(sorted(self._override_sections))
                    msg = (
                        "Unknown config section "
                        f"'{config_name}' in override key '{key}'. "
                        f"Valid sections are: {valid_configs}"
                    )
                    raise ValueError(msg)

                valid_attrs = _override_keys(type(getattr(self, config_name)))
                if attr_name not in valid_attrs:
                    valid_options = ", ".join(sorted(valid_attrs))
                    msg = (
                        "Unknown option "
                        f"'{attr_name}' for config section '{config_name}' "
                        f"in override key '{key}'. Valid options are: {valid_options}"
                    )
                    raise ValueError(msg)

                if config_name not in parsed_overrides:
                    parsed_overrides[config_name] = {}
                parsed_overrides[config_name][attr_name] = value
            else:
                msg = (
                    f"Config override '{key}' must use double-underscore notation "
                    "(e.g., 'quantity_repr__short_arrays')"
                )
                raise ValueError(msg)

        return _ConfigContext(self, parsed_overrides)

    def update_config(self, cfg: Config) -> None:
        """Apply a traitlets ``Config`` to this config and its nested sections.

        ``traitlets``'s own ``update_config`` only touches *this* object's
        traits, but the display settings actually live on the eagerly-built
        nested configs. Forward the config to every nested section this config
        declares in ``_override_sections`` (e.g. ``quantity_repr`` /
        ``quantity_str`` for ``UnxtConfig``) so ``config.update_config(cfg)``
        with e.g. ``cfg.QuantityReprConfig.short_arrays = "compact"`` takes
        effect instead of silently doing nothing.
        """
        # ``super()`` resolves through the concrete class's MRO to
        # ``Configurable.update_config`` (this mixin is combined with it).
        super().update_config(cfg)  # type: ignore[misc]  # pylint: disable=no-member
        for name in self._override_sections:
            getattr(self, name).update_config(cfg)


class UnxtConfig(AbstractUnxtConfig, SingletonConfigurable):
    """Configuration for unxt.

    This is a singleton configuration object that controls how quantities
    and other objects are displayed, and what a failed run-time check does.

    The config uses a hierarchical structure with separate config objects
    for different components:

    - ``quantity_repr``: Configuration for Quantity.__repr__()
    - ``quantity_str``: Configuration for Quantity.__str__()
    - ``runtime_checks``: What to do if a check fails in a compiled function

    The config can be used as a context manager for temporary, thread-local
    configuration changes that are automatically restored on exit.

    Examples
    --------
    >>> import unxt as u

    Access nested config

    >>> u.config.quantity_repr.short_arrays
    False

    Modify config globally

    >>> u.config.quantity_repr.short_arrays = "compact"  # doctest: +SKIP
    >>> u.config.quantity_repr.use_short_name = True  # doctest: +SKIP

    Use as context manager for temporary changes (thread-local)

    >>> with u.config.override(
    ...     quantity_repr__short_arrays="compact", quantity_repr__use_short_name=True
    ... ):
    ...     q = u.Q([1, 2, 3], "m")
    ...     print(repr(q))
    Q([1, 2, 3], unit='m')

    Config restored after exiting context

    >>> print(repr(q))
    Quantity(Array([1, 2, 3], dtype=int32), unit='m')

    """

    # Configurable classes that are part of this config hierarchy
    classes: ClassVar[list[type]] = [
        QuantityReprConfig,
        QuantityStrConfig,
        RuntimeChecksConfig,
    ]
    _override_sections: ClassVar[tuple[str, ...]] = (
        "quantity_repr",
        "quantity_str",
        "runtime_checks",
    )

    def __init__(self, **kwargs: Any) -> None:
        """Initialize UnxtConfig with nested config instances."""
        super().__init__(**kwargs)
        # Initialize child configs with parent config for inheritance
        self.quantity_repr = QuantityReprConfig(config=self.config, parent=self)
        self.quantity_str = QuantityStrConfig(config=self.config, parent=self)
        self.runtime_checks = RuntimeChecksConfig(config=self.config, parent=self)

    def reload(self) -> bool:
        """Re-read configuration from the nearest project ``pyproject.toml``.

        The ``[tool.unxts.unxt]`` section is auto-loaded once at import, using
        the current working directory at that moment. If ``unxt`` was imported
        before the process changed into the project directory (common in
        notebooks and test runners), that section is missed; call this to pick
        it up. Only keys present in the file are applied (overwriting the
        current value); any other settings keep their current value.

        Returns
        -------
        bool
            Whether any configuration was found and applied. This is ``False``
            if no ``pyproject.toml`` was found from the current directory, it
            could not be read/parsed, or it had no ``[tool.unxts.unxt]``
            settings -- letting callers detect a no-op reload. (A missing or
            malformed file is never raised, matching the import-time behavior.)

        Examples
        --------
        >>> import unxt as u
        >>> loaded = u.config.reload()  # re-read pyproject.toml from the cwd

        """
        return _auto_load_project_toml_config(self, stacklevel=3)


@dataclass(slots=True)
class _ConfigContext:
    """Context manager for temporary config changes.

    This class should not be instantiated directly. Use
    `config.override(**kwargs)` to create a context manager.
    """

    config: AbstractUnxtConfig
    overrides: dict[str, dict[str, Any]]  # {config_name: {attr: value}}
    # One entry per active ``with``, so that a context can be entered again
    # while it is active.
    _stacks: list[contextlib.ExitStack] = field(
        default_factory=list, init=False, repr=False
    )

    def __enter__(self) -> AbstractUnxtConfig:
        """Enter context, applying thread-local config overrides."""
        with contextlib.ExitStack() as stack:
            for config_name, attrs in self.overrides.items():
                # Get the nested config object
                nested_config = getattr(self.config, config_name)
                # Delegate to nested config contexts to preserve thread-local
                # behavior.
                stack.enter_context(nested_config.override(**attrs))
            # If an override fails, the ones before it are undone here.
            self._stacks.append(stack.pop_all())

        return self.config

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        """Exit context, restoring previous config values."""
        self._stacks.pop().__exit__(exc_type, exc_val, exc_tb)


def _find_pyproject(start: Path, /) -> Path | None:
    """Find nearest ``pyproject.toml`` from ``start`` up to filesystem root."""
    for directory in (start, *start.parents):
        candidate = directory / "pyproject.toml"
        if candidate.is_file():
            return candidate
    return None


# Mapping from TOML path to Config class name
_TOML_PATH_TO_CONFIG_CLASS: Final = {
    ("quantity", "repr"): "QuantityReprConfig",
    ("quantity", "str"): "QuantityStrConfig",
    ("runtime_checks",): "RuntimeChecksConfig",
}


def _walk_toml_config(
    data: dict[str, Any],
    path: tuple[str, ...] = (),
    *,
    path_to_class: dict[tuple[str, ...], str] | None = None,
) -> dict[str, Config]:
    r"""Walk nested TOML dict and build Config objects for known paths.

    This function recursively walks the parsed TOML structure and creates
    Config objects for recognized configuration paths.

    Parameters
    ----------
    data : dict
        Nested dictionary from parsed TOML (e.g., tool.unxts.unxt section)
    path : tuple of str
        Current path in the nested structure (e.g., ("quantity", "repr"))
    path_to_class : dict
        Mapping from TOML sub-path to Config class name. Defaults to unxt's
        own mapping; other packages (e.g. ``unxts.parametric``) pass their own.

    Returns
    -------
    dict[str, Config]
        Mapping from Config class names to Config objects
        (e.g., {"QuantityReprConfig": Config({"short_arrays": "compact"})})

    Examples
    --------
    >>> import tomllib
    >>> from pathlib import Path
    >>> toml = '[tool.unxts.unxt.quantity.repr]\nshort_arrays = "compact"\n'
    >>> data = tomllib.loads(toml)["tool"]["unxts"]["unxt"]
    >>> configs = _walk_toml_config(data)
    >>> "QuantityReprConfig" in configs
    True

    """
    if path_to_class is None:
        path_to_class = _TOML_PATH_TO_CONFIG_CLASS

    result: dict[str, Config] = {}

    for key, value in data.items():
        current_path = (*path, key)

        # Check if this path maps to a known Config class
        if current_path in path_to_class:
            config_class_name = path_to_class[current_path]
            if isinstance(value, dict):
                result[config_class_name] = Config(value)
        elif isinstance(value, dict):
            # Continue walking nested dicts
            nested_result = _walk_toml_config(
                value, current_path, path_to_class=path_to_class
            )
            result.update(nested_result)

    return result


def _load_toml_config_from_pyproject(
    path: Path,
    /,
    *,
    tool_path: tuple[str, ...] = ("unxts", "unxt"),
    path_to_class: dict[tuple[str, ...], str] | None = None,
) -> Config:
    """Load a ``[tool.<...>]`` section from a ``pyproject.toml`` file.

    Supports both nested sections and dotted keys:

    Nested sections:
        [tool.unxts.unxt.quantity.repr]
        short_arrays = "compact"
        use_short_name = true

    Dotted keys:
        [tool.unxts.unxt]
        quantity.repr.short_arrays = "compact"
        quantity.repr.use_short_name = true

    Both syntaxes produce identical configuration.

    Parameters
    ----------
    path : Path
        Path to pyproject.toml file
    tool_path : tuple of str
        Keys under ``[tool]`` to navigate into (e.g. ``("unxts", "unxt")`` or
        ``("unxts", "parametric")``). Defaults to unxt's own section,
        ``[tool.unxts.unxt]``.
    path_to_class : dict
        Mapping from TOML sub-path to Config class name (passed through to
        :func:`_walk_toml_config`).

    Returns
    -------
    Config
        Traitlets Config object with nested configuration

    """
    with path.open("rb") as f:
        data = tomllib.load(f)
    return _config_from_toml_data(
        data, tool_path=tool_path, path_to_class=path_to_class
    )


def _config_from_toml_data(
    data: dict[str, Any],
    /,
    *,
    tool_path: tuple[str, ...] = ("unxts", "unxt"),
    path_to_class: dict[tuple[str, ...], str] | None = None,
) -> Config:
    """Build a :class:`Config` from already-parsed ``pyproject.toml`` data.

    Split from :func:`_load_toml_config_from_pyproject` so a caller that has
    already parsed the file (e.g. :func:`_auto_load_project_toml_config`, which
    also needs the raw data for the legacy-section check) can reuse it without
    re-reading and re-parsing the file.
    """
    if path_to_class is None:
        path_to_class = _TOML_PATH_TO_CONFIG_CLASS

    # Navigate to the tool.<tool_path> section
    section: Any = data.get("tool")
    for key in tool_path:
        if not isinstance(section, dict):
            return Config()
        section = section.get(key)
    if not isinstance(section, dict):
        return Config()

    # Walk the nested structure and build Config objects
    config_dict = _walk_toml_config(section, path_to_class=path_to_class)

    # Build final Config object
    config = Config()  # pylint: disable=redefined-outer-name
    for class_name, class_config in config_dict.items():
        config[class_name] = class_config

    return config


# Mapping from Config class name to config object
_CONFIG_CLASS_TO_INSTANCE: Final[dict[str, Any]] = {}


def config_class_mapping(cfg: Any, /) -> dict[str, Any]:
    """Map each nested section's config-class *name* to its instance on ``cfg``.

    Shared with the satellite packages that mirror this config structure (e.g.
    ``unxts.parametric``), which key their TOML sections by class name too.
    """
    return {
        type(instance).__name__: instance
        for instance in (
            getattr(cfg, name)
            for name in cfg._override_sections  # noqa: SLF001
        )
    }


def apply_config_sections(loaded: Any, class_to_instance: dict[str, Any], /) -> bool:
    """Apply loaded TOML sections to their config instances.

    Returns whether any value was actually applied -- a non-empty section whose
    keys are all unknown, or whose every ``setattr`` is rejected, must not
    report success.

    Unknown sections, unknown keys, and values traitlets rejects are all
    skipped rather than raised: project configuration must never break an
    import. Shared with the satellite packages that mirror this structure, so
    the skip policy is defined once.
    """
    applied = False
    for class_name, class_config in loaded.items():
        instance = class_to_instance.get(class_name)
        if instance is None:
            continue

        valid_keys = _override_keys(type(instance))
        for key, value in class_config.items():
            if key not in valid_keys:
                continue
            try:
                setattr(instance, key, value)
            except (TraitError, AttributeError):
                continue
            applied = True

    return applied


def _initialize_config_mapping(cfg: UnxtConfig) -> None:
    """Initialize the mapping from config class names to instances.

    This must be called after creating the UnxtConfig instance.
    """
    _CONFIG_CLASS_TO_INSTANCE.update(config_class_mapping(cfg))


def _warn_if_legacy_unxt_config(
    data: dict[str, Any], /, *, stacklevel: int = 2
) -> None:
    """Warn if the deprecated ``[tool.unxt]`` pyproject section is present.

    Takes the already-parsed ``pyproject.toml`` data. Before the namespace
    rename (unxt#685), configuration lived under ``[tool.unxt]``; it is now read
    from ``[tool.unxts.unxt]``. A leftover ``[tool.unxt]`` section is silently
    ignored, so warn the user to migrate. ``stacklevel`` is forwarded to
    :func:`warnings.warn` so callers can attribute the warning to the user's
    call site (e.g. their ``import`` or ``config.reload()``).
    """
    tool = data.get("tool")
    if isinstance(tool, dict) and isinstance(tool.get("unxt"), dict):
        warnings.warn(
            "The '[tool.unxt]' pyproject.toml section is deprecated and ignored; "
            "unxt now reads its configuration from '[tool.unxts.unxt]'. Move your "
            "settings there.",
            DeprecationWarning,
            stacklevel=stacklevel,
        )


def _auto_load_project_toml_config(cfg: UnxtConfig, /, *, stacklevel: int = 2) -> bool:
    """Auto-load nearest project TOML config without raising import-time errors.

    This function:

    1. Searches for nearest pyproject.toml from cwd
    2. Loads [tool.unxts.unxt] configuration
    3. Applies valid settings to config instances
    4. Silently ignores invalid values or missing files

    ``stacklevel`` is the caller's distance from this function, forwarded (offset
    by this frame) to the legacy-config `DeprecationWarning` so it points at the
    user's site. Returns whether any configuration was found and applied.
    """
    pyproject = _find_pyproject(Path.cwd())
    if pyproject is None:
        return False

    # Read and parse the file once, then reuse the data for both the legacy
    # deprecation check and the config load.
    try:
        with pyproject.open("rb") as f:
            data = tomllib.load(f)
    except (OSError, tomllib.TOMLDecodeError):
        # Never fail import because project config is missing or malformed.
        return False

    _warn_if_legacy_unxt_config(data, stacklevel=stacklevel + 1)
    loaded = _config_from_toml_data(data)

    if not loaded:
        return False

    return apply_config_sections(loaded, _CONFIG_CLASS_TO_INSTANCE)


# Create the global singleton instance
config = UnxtConfig.instance()
_initialize_config_mapping(config)
_auto_load_project_toml_config(config)
