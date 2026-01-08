% Python function signature:
% def set_dataman_bufsize(server_host: str, bufsize: int, timeout: float = DEFAULT_TIMEOUT) -> str:
function adios_dm_set_dataman_bufsize(server_host, bufsize, timeout)
    if (nargin < 3)
        timeout = '';
    end

    git_pull = false;

    full_path = fileparts(which('adios_dm_set_dataman_bufsize.m'));  % python file must be in same directory
    if (git_pull)
        wd = pwd();
        cd(full_path);
        [git_status, git_cmdout] = system('git pull origin master');
        cd(wd);
    end

    if ~any(strcmpi(string(py.sys.path), full_path))
        py.sys.path().append(full_path);
    end
    dm_mod = py.importlib.import_module('dataman_client');
    
    if (isempty(timeout))
        ret = py.dataman_client.set_dataman_bufsize(server_host, py.int(bufsize));
    else
        ret = py.dataman_client.set_dataman_bufsize(server_host, py.int(bufsize), py.float(timeout));
    end
    if (int32(ret) ~= bufsize)
        error("adios_dm_set_dataman_bufsize: bufsize not set correctly");
    end
end