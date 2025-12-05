function results = dataman_request_batch(server_host, files, variables, starts, counts, timeout, checksum_method)
    % dataman_request_batch: request multiple slices / timesteps from DataMan server
    % Returns cell array of structs: {meta, data} for each file
    if nargin < 6
        timeout = 30;
    end
    if nargin < 7
        checksum_method = 'none';
    end

    % ensure Python path includes client.py
    full_path = which('dataman_request_batch.m');  % python file must be in same directory
    % py.sys.path.append(full_path);

    % convert to py.list
    files_py = py.list(files);
    variables_py = py.list(variables);
    if nargin>=4 && ~isempty(starts)
        starts_py = py.list(starts);
    else
        starts_py = py.None;
    end
    if nargin>=5 && ~isempty(counts)
        counts_py = py.list(counts);
    else
        counts_py = py.None;
    end

    py_res = py.dataman_client.request_slices(server_host, files_py, variables_py, starts_py, counts_py, int(timeout), checksum_method);

    results = struct();

    for (k=1:length(files))         % for multiple variables, data is interleaved - var 1 ts 1, var 2 ts 1, var 1 ts 2, var 2 ts 2, ....
        i_ts = (k-1) * length(variables) + 1;  % starting elem of variables belonging to a timestep

        for (i = 1:length(variables))
            meta_py = py_res{i_ts+i-1}{1};
            data_py = py_res{i_ts+i-1}{2};

            % Convert meta
            try
                meta_json = char(py.json.dumps(meta_py));
                meta = jsondecode(meta_json);
            catch
                meta = struct();
            end
            % Convert numpy -> MATLAB array with dtype preservation
            try
                if (isa(data_py, 'py.numpy.ndarray'))
                    dtype_str = char(data_py.dtype.name);
                elseif (isa(data_py, 'py.str'))
                    dtype_str = 'char';
                elseif (isa(data_py, 'py.bytes'))
                    dtype_str = 'bytes';
                elseif (isa(data_py, 'py.bool'))
                    dtype_str = 'bool';
                elseif (isa(data_py, 'py.int'))
                    dtype_str = 'int64';
                elseif (isa(data_py, 'py.float'))
                    dtype_str = 'float64';
                else
                    dtype_str = '';
                end

                switch dtype_str
                    case 'float64'
                        arr = double(data_py);
                    case 'float32'
                        arr = single(data_py);
                    case 'int32'
                        arr = int32(data_py);
                    case 'int64'
                        arr = int64(data_py);
                    case 'uint32'
                        arr = uint32(data_py);
                    case 'uint64'
                        arr = uint64(data_py);
                    case 'char'
                        arr = char(data_py);
                    case 'bytes'
                        arr = native2unicode(uint8(data_py), 'UTF-8');
                    case 'bool'
                        arr = logical(data_py);
                    otherwise
                        arr = data_py;
                end
            catch
                arr = data_py;
            end

            if (isnumeric(arr) && ~isscalar(arr))
                if (k == 1)
                    results.(variables{i}) = zeros(size(arr,1),size(arr,2),length(files));
                end
                results.(variables{i})(:,:,k) = arr;
            elseif (isnumeric(arr) && isscalar(arr))
                if (k == 1)
                    results.(variables{i}) = zeros(length(files),1);
                end
                results.(variables{i})(k,1) = arr;
            else  % else just default to a cell array, IDK what it is...
                if (k == 1)
                    results.(variables{i}) = cell(length(files),1);
                end
                results.(variables{i}){k} = arr;
            end
            results.(strcat('meta_',variables{i}))(k).meta = meta;
        end  % end loop over variables
    end  % end loop over files
end  % end function
