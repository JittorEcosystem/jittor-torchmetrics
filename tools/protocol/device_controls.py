import os
import subprocess
from _installed_source_proof import require

def device_controls(torch, device):
    visible = os.environ.get('CUDA_VISIBLE_DEVICES')
    result = {'cuda_visible_devices': visible, 'cuda_available': bool(torch.cuda.is_available())}
    if device == 'cpu':
        require(visible == '' and not result['cuda_available'], 'component CPU must explicitly hide CUDA')
        return result
    import ctypes
    import uuid

    require(result['cuda_available'] and visible and ',' not in visible, 'component needs one explicitly allocated CUDA device')
    driver = ctypes.CDLL('libcuda.so.1')
    ordinal, identifier = ctypes.c_int(), ctypes.create_string_buffer(16)
    require(driver.cuDeviceGet(ctypes.byref(ordinal), 0) == 0
            and driver.cuDeviceGetUuid(identifier, ordinal) == 0, 'Cannot query actual component CUDA UUID')
    observed = 'GPU-' + str(uuid.UUID(bytes=identifier.raw))
    rows = [line.split(', ') for line in subprocess.check_output(
        ['nvidia-smi', '--query-gpu=index,uuid', '--format=csv,noheader'], text=True).splitlines()]
    selected = [row for row in rows if visible in row]
    require(len(selected) == 1 and selected[0][1] == observed, 'Actual component CUDA allocation differs from request')
    result['cuda_device'] = {'logical_index': 0, 'physical_index': int(selected[0][0]), 'uuid': observed}
    return result
