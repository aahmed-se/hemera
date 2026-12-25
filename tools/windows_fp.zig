// Blood emits MSVC-compatible COFF objects. When linked with MinGW's UCRT,
// provide the floating-point marker normally supplied by the MSVC runtime.
pub export var _fltused: c_int = 1;
