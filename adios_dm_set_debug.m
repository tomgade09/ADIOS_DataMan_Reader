% Python function signature:
% def set_debug_messages(server_host: str, debug: bool = True, timeout: float = DEFAULT_TIMEOUT) -> bool:
function adios_dm_set_debug(server_host, debug, timeout)
    if (nargin < 3)
        timeout = '';
    end
    
    git_pull = false;

    full_path = fileparts(which('adios_dm_set_debug.m'));  % python file must be in same directory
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
        ret = py.dataman_client.set_debug_messages(server_host, py.bool(debug));
    else
        ret = py.dataman_client.set_debug_messages(server_host, py.bool(debug), py.float(timeout));
    end
    if (logical(ret) ~= debug)
        error("adios_dm_set_debug: debug flag not set correctly");
    end
end