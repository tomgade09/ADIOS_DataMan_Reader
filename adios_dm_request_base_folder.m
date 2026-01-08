% Python function signature:
% def request_base_folder(server_host: str, timeout: float = DEFAULT_TIMEOUT) -> str:
function fold = adios_dm_request_base_folder(server_host, timeout)
    if (nargin < 2)
        timeout = '';
    end

    git_pull = false;

    full_path = fileparts(which('adios_dm_request_base_folder.m'));  % python file must be in same directory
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
        fold = py.dataman_client.request_base_folder(server_host);
    else
        fold = py.dataman_client.request_base_folder(server_host, py.float(timeout));
    end

    fold = string(fold);
end