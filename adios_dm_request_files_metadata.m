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

    if (isstring(files) && numel(files) > 1)
        error("dataman_client_request_files_metadata: String arrays not supported")
    end
    if isstring(files) || ischar(files)
        files = split(files, ',');   % has side effect of putting non comma-delimited strings into a 1x1 cell array
    end
    
    if (isempty(timeout))
        meta = py.dataman_client.request_files_metadata(server_host, py.list(files));
    else
        meta = py.dataman_client.request_files_metadata(server_host, py.list(files), py.float(timeout));
    end

    meta = sanitize_python_dict_keys_return_struct(meta);
end

function str = sanitize_python_dict_keys_return_struct(dict)
    keys = cell(py.list(dict.keys()));
    values = cell(py.list(dict.values()));

    str = struct();

    for i = 1:numel(keys)
        [~, name, ext] = fileparts(string(keys{i}));
        valid_name = matlab.lang.makeValidName(name + ext);
        str.(valid_name) = struct(values{i});

        fn = fieldnames(str.(valid_name));
        for j = 1:numel(fn)
            str.(valid_name).(fn{j}) = struct(str.(valid_name).(fn{j}));
            str.(valid_name).(fn{j}).AvailableStepsCount = int32(str.(valid_name).(fn{j}).AvailableStepsCount);
            str.(valid_name).(fn{j}).Max = double(str.(valid_name).(fn{j}).Max);
            str.(valid_name).(fn{j}).Min = double(str.(valid_name).(fn{j}).Min);
            str.(valid_name).(fn{j}).Shape = int32(str.(valid_name).(fn{j}).Shape);
            str.(valid_name).(fn{j}).SingleValue = logical(str.(valid_name).(fn{j}).SingleValue);
            str.(valid_name).(fn{j}).Type = string(str.(valid_name).(fn{j}).Type);
        end
    end
end