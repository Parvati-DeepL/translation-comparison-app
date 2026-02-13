# Use an official Node.js runtime as a parent image for the build stage
FROM node:24.8-alpine AS build
# Set the working directory to /app
WORKDIR /app
# Copy package.json and package-lock.json to the container
COPY package*.json ./
# Install app dependencies
RUN npm install
# Copy the rest of the application code to the container
COPY . .


# Run the build process (for nextJS or other apps that require it)

COPY server.js server.js

# Use the same parent image for the run stage
FROM node:24.8-alpine AS prod
WORKDIR /app
# Copy only the application artifacts needed to run the application
COPY --from=build /app/public ./public
COPY --from=build /app/server.js ./server.js 
COPY --from=build /app ./
 

# Ensure server.js is copied with the correct name


COPY package*.json ./
RUN npm install --only=production
# Indicate that the application listens on port 8080
EXPOSE 8080


RUN chown -R 1000:1000 /app
# Set UID:GID to 1000:1000 for non-root execution
USER 1000:1000


# Start the application
CMD ["node", "server.js"]
# CMD ["npm", "run" "start"]
