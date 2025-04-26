import os
import csv

class Logger:
    """
    logs agent actions, market states, rewards, and relevant information to a csv file

    usage:
        logger = Logger(output_file, headers=None)
        for each step:
            logger.log_step(step_idx=step_idx, timestamp=timestamp, mid_price=mid_price, action=action, reward=reward, ..., etc)
    """

    def __init__(self, output_file, headers=None):
        self.output_file = output_file
        self.headers = headers
        
        dirname = os.path.dirname(output_file)
        if dirname:
            os.makedirs(dirname, exist_ok=True)

        self._file = open(self.output_file, 'w', newline='')
        self._writer = None

    def log_step(self, **logging_data):
        """
        logs a single step of information to the csv

        :param logging_data: dictionary containing data to be logged
        """
        if self._writer is None:
            if self._headers is None:
                self.headers = list(logging_data.keys())
            self._writer = csv.DictWriter(self._file, fieldnames=self.headers)
            self._writer.writeheader()

        row = {col: logging_data.get(col, '') for col in self.headers}

        self._writer.writerow(logging_data)
    
    def close(self):
        """
        closes csv file
        """
        if self._file:
            self._file.close()
            self._file = None
            self._writer = None