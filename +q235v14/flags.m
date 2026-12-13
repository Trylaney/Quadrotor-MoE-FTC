function [imm,supervisor]=flags(mode)
imm=ismember(mode,[6 8 9]);supervisor=ismember(mode,[7 8 9]);
end
