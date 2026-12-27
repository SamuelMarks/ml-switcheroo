"""Common ISA Register Allocation Pipeline."""

import contextlib
import typing
import uuid

from ml_switcheroo.core.compiler.ir import LogicalGraph

# We use generic type bounds so the allocator can return architecture-specific register AST nodes.
T = typing.TypeVar("T")
RegT_co = typing.TypeVar("RegT_co", covariant=True)


class RegisterAllocatorProtocol(typing.Protocol[RegT_co]):
  """Protocol matching the register allocation interface expected by macro expanders."""

  def get_register(self, var_name: str) -> RegT_co:
    """Retrieve or allocate a physical register for a symbolic variable name.

    Args:
        var_name: Symbolic variable or node identifier.

    Returns:
        Architecture-specific register CST node.
    """
    ...

  def allocate_temp(self) -> RegT_co:
    """Allocate a fresh temporary physical register.

    Returns:
        Architecture-specific temporary register CST node.
    """
    ...


class GenericRegisterAllocator(typing.Generic[T]):
  """Generic Register Allocator for Hardware ISAs.

  Implements liveness analysis, reserved ABI register exclusion, scoped temporary
  register recycling, and linear-scan register allocation specialized by AMD RDNA
  and NVIDIA SASS.

  Attributes:
      max_registers: Maximum physical register pool capacity.
      register_factory: Factory mapping physical register index to register CST node.
      reserved_ids: Frozenset of physical register indices excluded from general allocation.
      abi_input_ids: Ordered tuple of reserved ABI register indices available for kernel inputs.
  """

  def __init__(
    self,
    max_registers: int,
    register_factory: typing.Callable[[int], T],
    *,
    reserved_ids: frozenset[int] = frozenset(),
    abi_input_ids: tuple[int, ...] = (),
  ) -> None:
    """Initialize the register allocator with pool capacity, factory, and optional reserved ABI IDs.

    Args:
        max_registers: Maximum number of physical registers in the pool.
        register_factory: Callable constructing an architecture register node from an integer index.
        reserved_ids: Physical register indices reserved for kernel ABI parameters or base pointers.
        abi_input_ids: Optional ordered tuple of ABI input register indices for ``Input`` graph nodes.
    """
    self.max_registers = max_registers
    self.register_factory = register_factory
    self.reserved_ids: frozenset[int] = frozenset(reserved_ids)
    self.abi_input_ids: tuple[int, ...] = tuple(abi_input_ids)

    self._var_to_reg_id: dict[str, int] = {}
    self._free_pool: list[int] = [i for i in range(max_registers) if i not in self.reserved_ids]
    self._abi_input_cursor: int = 0
    self._liveness_map: dict[str, int] = {}
    self._temp_entries: list[tuple[str, T]] = []

  def free_register(self, var_name: str) -> None:
    """Release the register assigned to ``var_name`` back into the available pool unless ABI-reserved.

    Args:
        var_name: Symbolic variable identifier whose register can be reused.
    """
    if var_name in self._var_to_reg_id:
      reg_id = self._var_to_reg_id.pop(var_name)
      if reg_id not in self.reserved_ids and reg_id not in self._free_pool:
        self._free_pool.append(reg_id)

  def get_abi_input_register(self, var_name: str) -> T:
    """Bind ``var_name`` to the next reserved ABI input register, or fall back to ``get_register``.

    Args:
        var_name: Graph ``Input`` node identifier.

    Returns:
        Constructed register node of type ``T``.
    """
    if var_name in self._var_to_reg_id:
      return self.register_factory(self._var_to_reg_id[var_name])
    if self._abi_input_cursor < len(self.abi_input_ids):
      reg_id = self.abi_input_ids[self._abi_input_cursor]
      self._abi_input_cursor += 1
      self._var_to_reg_id[var_name] = reg_id
      return self.register_factory(reg_id)
    return self.get_register(var_name)

  def get_register(self, var_name: str) -> T:
    """Retrieve the existing register for ``var_name`` or allocate the next available register.

    Args:
        var_name: Symbolic variable identifier.

    Returns:
        Constructed register node of type ``T``.

    Raises:
        ValueError: If the free register pool is exhausted.
    """
    if var_name in self._var_to_reg_id:
      return self.register_factory(self._var_to_reg_id[var_name])

    if not self._free_pool:
      raise ValueError(f"Register overflow! Exceeded {self.max_registers} registers.")

    reg_id = self._free_pool.pop(0)
    self._var_to_reg_id[var_name] = reg_id
    return self.register_factory(reg_id)

  def allocate_temp(self) -> T:
    """Allocate a uniquely named temporary register tracked for scoped recycling.

    Returns:
        Constructed temporary register node of type ``T``.
    """
    temp_name = f"__temp_{uuid.uuid4().hex[:8]}__"
    reg = self.get_register(temp_name)
    self._temp_entries.append((temp_name, reg))
    return reg

  def free_temp(self, reg: T) -> None:
    """Release a previously allocated temporary register back to the free pool.

    Args:
        reg: Temporary register node returned by ``allocate_temp``.
    """
    for idx in range(len(self._temp_entries) - 1, -1, -1):
      temp_name, entry_reg = self._temp_entries[idx]
      if entry_reg == reg:
        self._temp_entries.pop(idx)
        self.free_register(temp_name)
        return

  @contextlib.contextmanager
  def temp_scope(self) -> typing.Iterator[None]:
    """Context manager automatically recycling all temporaries allocated within the scope.

    Yields:
        ``None`` while temporary allocations are tracked.
    """
    depth = len(self._temp_entries)
    try:
      yield
    finally:
      while len(self._temp_entries) > depth:
        temp_name, _ = self._temp_entries.pop()
        self.free_register(temp_name)

  def reset(self) -> None:
    """Reset all variable bindings, free register pool, ABI input cursor, and liveness counters."""
    self._var_to_reg_id.clear()
    self._free_pool = [i for i in range(self.max_registers) if i not in self.reserved_ids]
    self._abi_input_cursor = 0
    self._liveness_map.clear()
    self._temp_entries.clear()

  def build_liveness(self, graph: LogicalGraph) -> None:
    """Compute reference-count liveness for each source node in a LogicalGraph.

    Args:
        graph: The LogicalGraph whose edges define consumer counts.
    """
    self._liveness_map.clear()
    for edge in graph.edges:
      if edge.source not in self._liveness_map:
        self._liveness_map[edge.source] = 0
      self._liveness_map[edge.source] += 1

  def record_usage(self, var_name: str) -> None:
    """Decrement remaining liveness count for ``var_name`` and free its register when zero.

    Args:
        var_name: Symbolic variable identifier that was just consumed.
    """
    if var_name in self._liveness_map:
      self._liveness_map[var_name] -= 1
      if self._liveness_map[var_name] <= 0:
        self.free_register(var_name)
