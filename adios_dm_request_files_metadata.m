% Python function signature:
% def request_files_metadata(server_host: str, files: list, timeout: float = DEFAULT_TIMEOUT) -> dict:
function meta = adios_dm_request_files_metadata(server_host, files, timeout)
    if (nargin < 3)
        timeout = '';
    end

    git_pull = false;

    full_path = fileparts(which('adios_dm_request_files_metadata.m'));  % python file must be in same directory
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

    if (isstring(files) && numel(files) > 1) || (isstring(variables) && numel(variables) > 1)
        error("dataman_client_request_files_data: String arrays not supported")
    end
    if isstring(files) || ischar(files)
        files = split(files, ',');   % has side effect of putting non comma-delimited strings into a 1x1 cell array
    end
    
    if (isempty(timeout))
        meta = py.dataman_client.request_files_metadata(server_host, py.list(files));
    else
        meta = py.dataman_client.request_files_metadata(server_host, py.list(files), py.float(timeout));
    end

    meta = struct(meta);
end