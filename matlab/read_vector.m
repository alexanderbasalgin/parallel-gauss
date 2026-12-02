function x = read_vector(path)
% Прочитать вектор (решение программы или эталон).
f = fopen(path, 'r', 'ieee-le');
n = fread(f, 1, 'int64=>double');
x = fread(f, n, 'double');
fclose(f);
end
