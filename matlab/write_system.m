function write_system(path, A, b)
% Записать систему в бинарный формат реализаций:
% int64 n, затем A по строкам (double), затем b (double), little-endian.
n = size(A, 1);
f = fopen(path, 'w', 'ieee-le');
fwrite(f, n, 'int64');
fwrite(f, A.', 'double');   % MATLAB хранит по столбцам, поэтому транспонируем
fwrite(f, b(:), 'double');
fclose(f);
end
