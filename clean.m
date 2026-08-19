% Define the parent directory containing your labeled folders
% IMPORTANT: Change this to your actual folder path
parentDir = "C:\Users\thanm\OneDrive\Desktop\dNi\splitImages"; 

% Number of images you want to keep per folder
numToKeep = 50;

% Get a list of all items in the parent directory
items = dir(parentDir);

% Filter out '.' and '..' and keep only the actual directories
subFolders = items([items.isdir]);
subFolders = subFolders(~ismember({subFolders.name}, {'.', '..'}));

% Define common image extensions (add others like '*.tif' if needed)
imageExts = {'*.jpg', '*.jpeg', '*.png', '*.bmp'};

% Loop through each labeled subfolder
for i = 1:length(subFolders)
    currentFolder = fullfile(parentDir, subFolders(i).name);
    fprintf('Processing folder: %s\n', subFolders(i).name);
    
    % Gather all image files matching the extensions in the current subfolder
    imageFiles = [];
    for j = 1:length(imageExts)
        imageFiles = [imageFiles; dir(fullfile(currentFolder, imageExts{j}))];
    end
    
    numImages = length(imageFiles);
    
    % Check if there are more than 50 images
    if numImages > numToKeep
        % Generate a random permutation of indices
        randomIndices = randperm(numImages);
        
        % Keep the first 50 random indices, mark the rest for deletion
        indicesToDelete = randomIndices(numToKeep + 1:end);
        
        % Loop through and delete the excess images
        for k = 1:length(indicesToDelete)
            fileToDelete = fullfile(currentFolder, imageFiles(indicesToDelete(k)).name);
            delete(fileToDelete);
        end
        fprintf('  -> Kept %d, deleted %d images.\n', numToKeep, length(indicesToDelete));
    else
        % If the folder already has 50 or fewer images, do nothing
        fprintf('  -> Only %d images found. None deleted.\n', numImages);
    end
end

disp('Random downsampling completed!');