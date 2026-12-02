function write_vector(path, x)
% Записать вектор: int64 n, затем x (double), little-endian.
f = fopen(path, 'w', 'ieee-le');
fwrite(f, numel(x), 'int64');
fwrite(f, x(:), 'double');
fclose(f);
end
