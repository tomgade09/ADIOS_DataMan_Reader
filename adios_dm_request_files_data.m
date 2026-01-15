function [data, meta] = adios_dm_request_files_data(server_host, files, variables, starts, counts, cast_to, timeout, checksum_method)
    % dataman_client_request_files_data: request multiple variables and files / timesteps from DataMan server
    if nargin < 4
        starts = [];
        counts = [];
    end
    if nargin == 4 && ~isempty(starts)
        error("adios_dm_request_files_data: if starts is specified, counts must also be specified");
    end
    if nargin < 6
        cast_to = '';
    end
    if nargin < 7
        timeout = 20;
    end
    if nargin < 8
        checksum_method = 'none';
    end
    perf = false;
    debug = false;
    git_pull = false;
    capture_diary = false;
    set_buf = false;
    buf = 512000000;

    if (strcmpi(server_host, '0.0.0.0') || isempty(py.list(server_host)))
        server_host = '10.4.57.16';
    end

    if (isstring(files))  % If string or string array, convert to cell array
        files = cellstr(files);
    end
    if (isstring(variables) && numel(variables) > 1)  % If string array, convert to cell array
        variables = cellstr(variables);
    end
    if ischar(files)
        files = split(files, ',');   % has side effect of putting non comma-delimited strings into a 1x1 cell array
    end
    if isstring(variables) || ischar(variables)
        variables = split(variables, ',');
    end
    if debug
        terminate(pyenv);
    end

    % ensure Python path includes dataman_client.py, git pull
    full_path = fileparts(which('adios_dm_request_files_data.m'));  % python file must be in same directory
    if (git_pull)
        wd = pwd();
        cd(full_path);
        [git_status, git_cmdout] = system('git pull origin master');
        cd(wd);
    end
    
    if ~any(strcmpi(string(py.sys.path), full_path))
        py.sys.path().append(full_path);
    end
    if (capture_diary)
        dt = string(datetime('now','TimeZone','local','Format','yyMMdd.HHmmss'));
        diary(string(full_path) + "/log/request" + dt + ".log");              % log to file
    end

    dm_mod = py.importlib.import_module('dataman_client');
    py.dataman_client.set_client_perf_messages(perf);
    py.dataman_client.set_debug_messages(server_host, debug);
    if set_buf
        py.dataman_client.set_dataman_bufsize(server_host, buf);
    end

    % convert to py.list
    files_py = py.list(files);
    variables_py = py.list(variables);
    if nargin>=4 && ~isempty(starts) && starts ~= py.None
        starts_py = py.list(int32(starts));
        if isempty(starts_py)  % stupid workaround since isempty("") == False for some reason
            starts_py = py.None;
        end
    else
        starts_py = py.None;
    end
    if nargin>=5 && ~isempty(counts) && counts ~= py.None
        counts_py = py.list(int32(counts));
        if isempty(counts_py)
            counts_py = py.None;
        end
    else
        counts_py = py.None;
    end

    % request_files_data(server_host, files, variables, starts=None, counts=None, timeout=30.0, checksum_method=DEFAULT_CKSUM, cast_to=None)
    py_res = py.dataman_client.request_files_data(server_host, files_py, variables_py, starts_py, counts_py, timeout, checksum_method, cast_to);

    keys = string(cell(py.list(py_res.keys())));
    data = struct();
    for (v = 1:numel(keys))  % Not my fav solution, max mem footprint is: py_res + 2x (py_res{var}) - for one var requested, this is 3x py_res
        if (contains(keys{v},"meta"))   % Ignoring / throwing out meta
            continue;
        end
        data.(keys{v}) = permute(cast_numpy_to_matlab(py_res{keys{v}}), [2,1,3]);
        py_res{keys{v}} = [];
    end

    meta = "";

    if (capture_diary)
        diary off
    end
end

function arr_m = cast_numpy_to_matlab(arr_n)
    try
        switch char(arr_n.dtype.name)
            case 'float64'
                arr_m = double(arr_n);
            case 'float32'
                arr_m = single(arr_n);
            case 'int32'
                arr_m = int32(arr_n);
            case 'int64'
                arr_m = int64(arr_n);
            case 'uint32'
                arr_m = uint32(arr_n);
            case 'uint64'
                arr_m = uint64(arr_n);
            case 'char'
                arr_m = char(arr_n);
            case 'bytes'
                arr_m = native2unicode(uint8(arr_n), 'UTF-8');
            case 'bool'
                arr_m = logical(arr_n);
            otherwise
                arr_m = arr_n;  % i.e. no idea what it is
        end
    catch
        arr_m = arr_n;
    end
end  % end function
