% Step 3 Revised: Crop faces using Frontal + Profile detectors combined
% Handles straight, left, right, up, down angles

dataset_path = "C:\Users\thanm\OneDrive\Desktop\dNi\splitImages";
output_path ="C:\Users\thanm\OneDrive\Desktop\dNi\croppedFace";

if ~exist(output_path, 'dir')
    mkdir(output_path);
end

% Two detectors combined
detector_frontal = vision.CascadeObjectDetector('FrontalFaceCART');
detector_frontal.MergeThreshold = 3;

detector_profile = vision.CascadeObjectDetector('ProfileFace');
detector_profile.MergeThreshold = 3;

padding = 30;

students = dir(dataset_path);
students = students([students.isdir] & ~startsWith({students.name}, '.'));

total_cropped = 0;
total_failed  = 0;

for i = 1:length(students)
    student_name = students(i).name;
    folder = fullfile(dataset_path, student_name);

    out_folder = fullfile(output_path, student_name);
    if ~exist(out_folder, 'dir')
        mkdir(out_folder);
    end

    img_files = [dir(fullfile(folder, '*.jpg')); dir(fullfile(folder, '*.png'))];

    cropped = 0;
    failed  = 0;

    for j = 1:length(img_files)
        img_path = fullfile(folder, img_files(j).name);

        try
            img = imread(img_path);

            if size(img, 3) == 3
                gray = rgb2gray(img);
            else
                gray = img;
            end

            % Try frontal first
            bboxes = step(detector_frontal, gray);

            % If frontal fails, try profile (left facing)
            if isempty(bboxes)
                bboxes = step(detector_profile, gray);
            end

            % If profile fails, try flipped image (right facing)
            if isempty(bboxes)
                gray_flipped = fliplr(gray);
                bboxes = step(detector_profile, gray_flipped);
                if ~isempty(bboxes)
                    % Flip bbox x-coordinate back to original image space
                    img_width = size(img, 2);
                    bboxes(:,1) = img_width - bboxes(:,1) - bboxes(:,3);
                end
            end

            % Pick best single bbox if multiple found
            if size(bboxes, 1) > 1
                % Pick largest face (most likely the main subject)
                areas = bboxes(:,3) .* bboxes(:,4);
                [~, idx] = max(areas);
                bboxes = bboxes(idx, :);
            end

            if size(bboxes, 1) == 1
                x = bboxes(1,1);
                y = bboxes(1,2);
                w = bboxes(1,3);
                h = bboxes(1,4);

                x1 = max(1, x - padding);
                y1 = max(1, y - padding);
                x2 = min(size(img,2), x + w + padding);
                y2 = min(size(img,1), y + h + padding);

                face_crop    = img(y1:y2, x1:x2, :);
                face_resized = imresize(face_crop, [128 128]);

                out_name = fullfile(out_folder, img_files(j).name);
                imwrite(face_resized, out_name);
                cropped = cropped + 1;
            else
                failed = failed + 1;
            end

        catch e
            fprintf('  Error: %s — %s\n', img_files(j).name, e.message);
            failed = failed + 1;
        end
    end

    fprintf('%-20s → cropped: %d  failed: %d\n', student_name, cropped, failed);
    total_cropped = total_cropped + cropped;
    total_failed  = total_failed  + failed;
end

fprintf('\nTotal cropped: %d  |  Total failed: %d\n', total_cropped, total_failed);
fprintf('Cropped faces saved to "%s"\n', output_path);