"""Hard memory quotas for trusted isolated workers on Windows and POSIX."""

import sys
from typing import Any

_WINDOWS_JOBS: list[Any] = []


def apply_memory_limit(maximum_bytes: int = 3 * 1024**3) -> dict[str, int | str]:
    """Apply an address-space/process-commit limit; fail if enforcement fails.

    Windows counts committed process memory; POSIX RLIMIT_AS bounds virtual address
    space. These are distinct OS measures, not interchangeable RSS measurements.
    The handle must remain alive until worker exit for the Windows job to persist.
    """
    if isinstance(maximum_bytes, bool) or not isinstance(maximum_bytes, int) or maximum_bytes < 32 * 1024**2:
        raise ValueError('Worker memory limit must be an integer of at least 32 MiB')
    if sys.platform != 'win32':
        import resource

        _, hard = resource.getrlimit(resource.RLIMIT_AS)
        effective = min(maximum_bytes, hard) if hard != resource.RLIM_INFINITY else maximum_bytes
        resource.setrlimit(resource.RLIMIT_AS, (effective, effective))
        return {'mechanism': 'RLIMIT_AS', 'maximum_bytes': effective}

    import ctypes
    from ctypes import wintypes

    class BasicLimits(ctypes.Structure):
        _fields_ = [('PerProcessUserTimeLimit', ctypes.c_longlong),
                    ('PerJobUserTimeLimit', ctypes.c_longlong), ('LimitFlags', wintypes.DWORD),
                    ('MinimumWorkingSetSize', ctypes.c_size_t), ('MaximumWorkingSetSize', ctypes.c_size_t),
                    ('ActiveProcessLimit', wintypes.DWORD), ('Affinity', ctypes.c_size_t),
                    ('PriorityClass', wintypes.DWORD), ('SchedulingClass', wintypes.DWORD)]

    class IOCounters(ctypes.Structure):
        _fields_ = [(name, ctypes.c_ulonglong) for name in
                    ('ReadOperationCount', 'WriteOperationCount', 'OtherOperationCount',
                     'ReadTransferCount', 'WriteTransferCount', 'OtherTransferCount')]

    class ExtendedLimits(ctypes.Structure):
        _fields_ = [('BasicLimitInformation', BasicLimits), ('IoInfo', IOCounters),
                    ('ProcessMemoryLimit', ctypes.c_size_t), ('JobMemoryLimit', ctypes.c_size_t),
                    ('PeakProcessMemoryUsed', ctypes.c_size_t), ('PeakJobMemoryUsed', ctypes.c_size_t)]

    kernel = ctypes.WinDLL('kernel32', use_last_error=True)
    kernel.CreateJobObjectW.argtypes = [ctypes.c_void_p, wintypes.LPCWSTR]
    kernel.CreateJobObjectW.restype = wintypes.HANDLE
    kernel.SetInformationJobObject.argtypes = [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD]
    kernel.SetInformationJobObject.restype = wintypes.BOOL
    kernel.AssignProcessToJobObject.argtypes = [wintypes.HANDLE, wintypes.HANDLE]
    kernel.AssignProcessToJobObject.restype = wintypes.BOOL
    kernel.GetCurrentProcess.restype = wintypes.HANDLE
    kernel.CloseHandle.argtypes = [wintypes.HANDLE]
    handle = kernel.CreateJobObjectW(None, None)
    if not handle:
        raise OSError(ctypes.get_last_error(), 'Cannot create worker memory-quota job')
    limits = ExtendedLimits()
    limits.BasicLimitInformation.LimitFlags = 0x100 | 0x2000  # PROCESS_MEMORY | KILL_ON_JOB_CLOSE
    limits.ProcessMemoryLimit = maximum_bytes
    try:
        if not kernel.SetInformationJobObject(handle, 9, ctypes.byref(limits), ctypes.sizeof(limits)):
            raise OSError(ctypes.get_last_error(), 'Cannot set worker memory quota')
        if not kernel.AssignProcessToJobObject(handle, kernel.GetCurrentProcess()):
            raise OSError(ctypes.get_last_error(), 'Cannot enforce worker memory quota')
    except BaseException:
        kernel.CloseHandle(handle)
        raise
    _WINDOWS_JOBS.append(handle)
    return {'mechanism': 'Windows Job Object process commit', 'maximum_bytes': maximum_bytes}
