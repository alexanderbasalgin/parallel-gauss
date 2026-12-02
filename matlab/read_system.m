function [A, b] = read_system(path)
% Прочитать систему из бинарного файла (формат write_system).
f = fopen(path, 'r', 'ieee-le');
n = fread(f, 1, 'int64=>double');
A = fread(f, [n n], 'double').';
b = fread(f, n, 'double');
fclose(f);
end
